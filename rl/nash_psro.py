"""
Priority #2 — Exact Symmetric Zero-Sum Nash Solver, Incremental Payoff Cache,
V5 Payoff JSON Exporter, Population Pruning, and Exploiter Mixture Evaluator.

Pure CPU / NumPy module (optional `scipy.optimize.linprog` acceleration with an
exact pure-NumPy Two-Phase Simplex LP + Multiplicative-Weights fallback).
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np


def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Union[str, Path], chunk_size: int = 1 << 20) -> str:
    """Computes streaming SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(Path(path), "rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def wilson_ci(successes: float, n: int, z: float = 1.959963984540054) -> Tuple[float, float, float]:
    """Wilson score interval for proportion `successes / n` in [0, 1]."""
    if n <= 0:
        return 0.5, 0.0, 1.0
    p = max(0.0, min(1.0, float(successes) / float(n)))
    z2 = z * z
    nf = float(n)
    denom = 1.0 + z2 / nf
    center = (p + z2 / (2.0 * nf)) / denom
    margin = (z * math.sqrt(max(0.0, (p * (1.0 - p) + z2 / (4.0 * nf)) / nf))) / denom
    return p, max(0.0, center - margin), min(1.0, center + margin)


# =============================================================================
# 1. Exact Symmetric Zero-Sum Maximin Nash Equilibrium Solver
# =============================================================================


@dataclass
class NashResult:
    weights: np.ndarray
    ev_vs_nash: np.ndarray
    exploitability: float
    game_value: float
    solver: str
    weights_ci_lo: Optional[np.ndarray] = None
    weights_ci_hi: Optional[np.ndarray] = None
    exploitability_ci_lo: Optional[float] = None
    exploitability_ci_hi: Optional[float] = None
    n_boot: int = 0
    seed: int = 0
    eff_support: Optional[float] = None
    tau: Optional[float] = None
    fixed_point_residual: Optional[float] = None

    def __post_init__(self) -> None:
        if self.eff_support is None and self.weights.size > 0:
            s2 = float(np.sum(np.square(self.weights, dtype=np.float64)))
            self.eff_support = (1.0 / s2) if s2 > 0.0 else 0.0

    def to_dict(self, names: Optional[Sequence[str]] = None) -> Dict[str, Any]:
        k = int(self.weights.shape[0])
        labels = list(names) if names is not None else [str(i) for i in range(k)]
        if len(labels) != k:
            raise ValueError(f"Expected {k} strategy names, got {len(labels)}")
        out: Dict[str, Any] = {
            "solver": self.solver,
            "game_value": round(float(self.game_value), 6),
            "exploitability": round(float(self.exploitability), 6),
            "weights": {lb: round(float(w), 6) for lb, w in zip(labels, self.weights.tolist())},
            "ev_vs_nash": {lb: round(float(ev), 6) for lb, ev in zip(labels, self.ev_vs_nash.tolist())},
        }
        if self.eff_support is not None:
            out["eff_support"] = round(float(self.eff_support), 6)
        if self.tau is not None:
            out["tau"] = float(self.tau)
        if self.fixed_point_residual is not None:
            out["fixed_point_residual"] = float(self.fixed_point_residual)
        if self.weights_ci_lo is not None and self.weights_ci_hi is not None:
            out["bootstrap_ci"] = {
                "n_boot": int(self.n_boot),
                "seed": int(self.seed),
                "weights_ci95": {
                    lb: [round(float(lo), 6), round(float(hi), 6)]
                    for lb, lo, hi in zip(labels, self.weights_ci_lo.tolist(), self.weights_ci_hi.tolist())
                },
                "exploitability_ci95": [
                    round(float(self.exploitability_ci_lo or 0.0), 6),
                    round(float(self.exploitability_ci_hi or 0.0), 6),
                ],
            }
        return out


def _simplex_min_lp(
    c: np.ndarray,
    A_eq: np.ndarray,
    b_eq: np.ndarray,
    max_pivots: int = 10000,
) -> Optional[np.ndarray]:
    """
    Exact Two-Phase Simplex solver for:
      min c^T x  subject to  A_eq x = b_eq,  x >= 0
    with Bland's anti-cycling rule. Pure NumPy, zero external dependencies.
    """
    m, n = A_eq.shape
    A = A_eq.astype(np.float64, copy=True)
    b = b_eq.astype(np.float64, copy=True)
    for i in range(m):
        if b[i] < 0.0:
            A[i] = -A[i]
            b[i] = -b[i]

    def _pivot(tab: np.ndarray, basis: List[int], row: int, col: int) -> None:
        tab[row] /= tab[row, col]
        mask = np.arange(tab.shape[0]) != row
        factors = tab[mask, col : col + 1]
        tab[mask] -= factors * tab[row : row + 1]
        basis[row] = col

    def _run_simplex(tab: np.ndarray, basis: List[int], n_vars: int) -> bool:
        eps = 1e-11
        for _ in range(max_pivots):
            rc = tab[-1, :n_vars]
            neg = np.flatnonzero(rc < -eps)
            if neg.size == 0:
                return True
            enter = int(neg[0])
            col = tab[:-1, enter]
            pos = np.flatnonzero(col > eps)
            if pos.size == 0:
                return False
            ratios = tab[pos, -1] / col[pos]
            min_r = float(np.min(ratios))
            ties = pos[np.abs(ratios - min_r) <= 1e-12]
            leave = int(min(ties, key=lambda r: basis[r]))
            _pivot(tab, basis, leave, enter)
        return False

    # Phase I
    n_tot = n + m
    tab1 = np.zeros((m + 1, n_tot + 1), dtype=np.float64)
    tab1[:m, :n] = A
    tab1[:m, n:n_tot] = np.eye(m, dtype=np.float64)
    tab1[:m, -1] = b
    tab1[-1, n:n_tot] = 1.0
    basis = list(range(n, n_tot))
    for i in range(m):
        tab1[-1] -= tab1[i]

    if not _run_simplex(tab1, basis, n_tot):
        return None
    if abs(float(tab1[-1, -1])) > 1e-7:
        return None

    # Drive remaining degenerate artificial variables out of the basis
    for i in range(m):
        if basis[i] >= n:
            nz = np.flatnonzero(np.abs(tab1[i, :n]) > 1e-10)
            if nz.size > 0:
                _pivot(tab1, basis, i, int(nz[0]))

    # Phase II
    tab2 = np.zeros((m + 1, n + 1), dtype=np.float64)
    tab2[:m, :n] = tab1[:m, :n]
    tab2[:m, -1] = tab1[:m, -1]
    tab2[-1, :n] = c.astype(np.float64)
    for i in range(m):
        bi = basis[i]
        if bi < n and abs(tab2[-1, bi]) > 1e-14:
            tab2[-1] -= tab2[-1, bi] * tab2[i]

    if not _run_simplex(tab2, basis, n):
        return None

    x = np.zeros((n,), dtype=np.float64)
    for i, bi in enumerate(basis):
        if bi < n:
            x[bi] = max(0.0, float(tab2[i, -1]))
    return x


def _solve_multiplicative_weights(A: np.ndarray, n_iters: int = 25000) -> np.ndarray:
    """
    Linearly-weighted Regret Matching+ / Optimistic Multiplicative-Weights fallback
    for symmetric zero-sum matrix `A` in `[-1, 1]`. Guaranteed convergence on any matrix.
    """
    k = A.shape[0]
    reg = np.zeros((k,), dtype=np.float64)
    avg = np.zeros((k,), dtype=np.float64)
    p = np.full((k,), 1.0 / k, dtype=np.float64)
    for it in range(1, n_iters + 1):
        u = A @ p
        val = float(p @ u)
        reg = np.maximum(0.0, reg + (u - val))
        s = float(reg.sum())
        p = (reg / s) if s > 1e-12 else np.full((k,), 1.0 / k, dtype=np.float64)
        avg += float(it) * p
    avg = np.clip(avg, 0.0, None)
    s_avg = float(avg.sum())
    return (avg / s_avg) if s_avg > 0.0 else np.full((k,), 1.0 / k, dtype=np.float64)


def _solve_nash_core(
    M: np.ndarray,
    *,
    allow_scipy: bool = True,
    allow_simplex: bool = True,
) -> Tuple[np.ndarray, np.ndarray, float, float, str]:
    """
    Core solver for normalized antisymmetric payoff matrix `M` (`K x K` in `[0, 1]`,
    `M[i, j] + M[j, i] = 1.0`, `M[i, i] = 0.5`).
    """
    k = M.shape[0]
    if k == 0:
        return np.empty((0,), dtype=np.float64), np.empty((0,), dtype=np.float64), 0.0, 0.5, "trivial"
    if k == 1:
        p = np.ones((1,), dtype=np.float64)
        ev = np.array([float(M[0, 0])], dtype=np.float64)
        return p, ev, max(0.0, float(ev[0] - 0.5)), float(ev[0]), "trivial"

    # Zero-sum payoff A in [-1, 1] with A[i, j] = 2*M[i, j] - 1, A = -A^T
    A = 2.0 * M - 1.0
    shift = max(1.0, float(-np.min(A)) + 1.0)
    B = A + shift  # strictly positive

    def _finalize(raw_p: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float, float]:
        p = np.clip(np.asarray(raw_p, dtype=np.float64), 0.0, None)
        # Snap numerical noise below 1e-12 to exact 0
        p = np.where(p < 1e-12, 0.0, p)
        s = float(p.sum())
        p = (p / s) if s > 0.0 else np.full((k,), 1.0 / k, dtype=np.float64)
        ev = M @ p
        expl = max(0.0, float(np.max(ev) - 0.5))
        gv = float(np.min(p @ M))
        return p, ev, expl, gv

    # 1. Exact LP via scipy.optimize.linprog (HiGHS)
    if allow_scipy:
        try:
            from scipy.optimize import linprog  # type: ignore

            res = linprog(
                c=np.ones((k,), dtype=np.float64),
                A_ub=-B.T,
                b_ub=-np.ones((k,), dtype=np.float64),
                bounds=(0.0, None),
                method="highs",
            )
            if res.success and res.x is not None and float(np.sum(res.x)) > 1e-12:
                p, ev, expl, gv = _finalize(res.x)
                return p, ev, expl, gv, "scipy_highs"
        except Exception:
            pass

    # 2. Exact Two-Phase Simplex LP in pure NumPy
    if allow_simplex:
        c_lp = np.concatenate((np.ones((k,), dtype=np.float64), np.zeros((k,), dtype=np.float64)))
        A_eq = np.concatenate((B.T, -np.eye(k, dtype=np.float64)), axis=1)
        b_eq = np.ones((k,), dtype=np.float64)
        sol = _simplex_min_lp(c_lp, A_eq, b_eq)
        if sol is not None:
            y = sol[:k]
            if float(y.sum()) > 1e-12:
                p, ev, expl, gv = _finalize(y)
                if expl < 1e-5:
                    return p, ev, expl, gv, "simplex_lp"

    # 3. Multiplicative-Weights / Regret Matching+ fallback
    p_mw = _solve_multiplicative_weights(A)
    p, ev, expl, gv = _finalize(p_mw)
    return p, ev, expl, gv, "multiplicative_weights"


def _validate_and_symmetrize_payoff(payoff_matrix: Any, tol: float = 1e-3) -> np.ndarray:
    M = np.asarray(payoff_matrix, dtype=np.float64)
    if M.ndim != 2 or M.shape[0] != M.shape[1]:
        raise ValueError(f"payoff_matrix must be square 2D, got shape {M.shape}")
    if M.size > 0 and not np.all(np.isfinite(M)):
        raise ValueError("payoff_matrix contains non-finite values")
    k = M.shape[0]
    if k == 0:
        return M.copy()
    if float(np.min(M)) < -tol or float(np.max(M)) > 1.0 + tol:
        raise ValueError(f"payoff_matrix entries must lie in [0, 1], got range [{np.min(M)}, {np.max(M)}]")
    anti_err = float(np.max(np.abs(M + M.T - 1.0)))
    if anti_err > tol:
        raise ValueError(f"payoff_matrix violates antisymmetry M[i,j]+M[j,i]=1.0 (max err={anti_err:.6f})")
    M_clean = np.clip(0.5 * (M + (1.0 - M.T)), 0.0, 1.0)
    np.fill_diagonal(M_clean, 0.5)
    return M_clean


def solve_symmetric_nash(
    payoff_matrix: Any,
    n_boot: int = 1000,
    seed: int = 0,
    *,
    pair_wdl: Optional[Union[Mapping[Tuple[int, int], Tuple[int, int, int]], np.ndarray]] = None,
    pair_seed_scores: Optional[Mapping[Tuple[int, int], Sequence[float]]] = None,
    allow_scipy: bool = True,
    allow_simplex: bool = True,
) -> NashResult:
    """
    Solves exact symmetric zero-sum maximin Nash equilibrium over `payoff_matrix`
    (`K x K` scores in `[0, 1]`, `M[i, j] + M[j, i] = 1.0`, `M[i, i] = 0.5`).

    Returns `NashResult` containing:
      - `weights` (`sum=1, >=0`)
      - `ev_vs_nash` (`M @ weights` per strategy, in `[0, 1]`)
      - `exploitability` (`max_i (M @ p)_i - 0.5`)
      - `game_value` (`min_j (p @ M)_j`, equal to `0.5` at exact symmetric Nash)
      - Optional `n_boot`-resample bootstrapped 95% CIs on every strategy's Nash weight
        (and exploitability) when `pair_wdl` or `pair_seed_scores` is supplied.
    """
    M = _validate_and_symmetrize_payoff(payoff_matrix)
    k = M.shape[0]
    weights, ev_vs_nash, expl, gv, solver_name = _solve_nash_core(
        M, allow_scipy=allow_scipy, allow_simplex=allow_simplex
    )

    ci_lo: Optional[np.ndarray] = None
    ci_hi: Optional[np.ndarray] = None
    expl_lo: Optional[float] = None
    expl_hi: Optional[float] = None
    did_boot = 0

    has_boot_data = (pair_seed_scores is not None and len(pair_seed_scores) > 0) or (
        pair_wdl is not None and (isinstance(pair_wdl, np.ndarray) and pair_wdl.size > 0 or not isinstance(pair_wdl, np.ndarray) and len(pair_wdl) > 0)
    )

    if k >= 2 and int(n_boot) > 0 and has_boot_data:
        nb = int(n_boot)
        rng = np.random.default_rng(int(seed))
        pair_boot_scores: Dict[Tuple[int, int], np.ndarray] = {}

        if pair_seed_scores is not None and len(pair_seed_scores) > 0:
            # Check if all provided pairs share the exact same seed count S (paired bootstrap)
            arrs: Dict[Tuple[int, int], np.ndarray] = {}
            lengths = set()
            for i in range(k):
                for j in range(i + 1, k):
                    if (i, j) in pair_seed_scores:
                        a = np.asarray(pair_seed_scores[(i, j)], dtype=np.float64)
                    elif (j, i) in pair_seed_scores:
                        a = 1.0 - np.asarray(pair_seed_scores[(j, i)], dtype=np.float64)
                    else:
                        continue
                    if a.size > 0:
                        arrs[(i, j)] = a
                        lengths.add(int(a.size))
            shared_idx: Optional[np.ndarray] = None
            if len(lengths) == 1:
                s_len = next(iter(lengths))
                shared_idx = rng.integers(0, s_len, size=(nb, s_len))
            for i in range(k):
                for j in range(i + 1, k):
                    if (i, j) in arrs:
                        a = arrs[(i, j)]
                        idx_b = shared_idx if shared_idx is not None else rng.integers(0, a.size, size=(nb, a.size))
                        pair_boot_scores[(i, j)] = a[idx_b].mean(axis=1)
                    else:
                        pair_boot_scores[(i, j)] = np.full((nb,), float(M[i, j]), dtype=np.float64)
        else:
            # Multinomial bootstrap from (w, d, l) counts
            wdl_arr = pair_wdl if isinstance(pair_wdl, np.ndarray) else None
            wdl_map = pair_wdl if not isinstance(pair_wdl, np.ndarray) else None
            for i in range(k):
                for j in range(i + 1, k):
                    w_ij: Optional[Tuple[int, int, int]] = None
                    if wdl_arr is not None:
                        w_ij = (int(wdl_arr[i, j, 0]), int(wdl_arr[i, j, 1]), int(wdl_arr[i, j, 2]))
                    elif wdl_map is not None:
                        if (i, j) in wdl_map:
                            t = wdl_map[(i, j)]
                            w_ij = (int(t[0]), int(t[1]), int(t[2]))
                        elif (j, i) in wdl_map:
                            t = wdl_map[(j, i)]
                            w_ij = (int(t[2]), int(t[1]), int(t[0]))
                    if w_ij is not None and (w_ij[0] + w_ij[1] + w_ij[2]) > 0:
                        w_c, d_c, l_c = max(0, w_ij[0]), max(0, w_ij[1]), max(0, w_ij[2])
                        n_tot = w_c + d_c + l_c
                        probs = np.array([w_c / n_tot, d_c / n_tot, l_c / n_tot], dtype=np.float64)
                        probs /= probs.sum()
                        draws = rng.multinomial(n_tot, probs, size=nb)
                        pair_boot_scores[(i, j)] = (draws[:, 0] + 0.5 * draws[:, 1]) / float(n_tot)
                    else:
                        pair_boot_scores[(i, j)] = np.full((nb,), float(M[i, j]), dtype=np.float64)

        w_boot = np.empty((nb, k), dtype=np.float64)
        e_boot = np.empty((nb,), dtype=np.float64)
        M_b = np.full((k, k), 0.5, dtype=np.float64)
        for b in range(nb):
            for (i, j), vals in pair_boot_scores.items():
                v = float(vals[b])
                M_b[i, j] = v
                M_b[j, i] = 1.0 - v
            wb, _, eb, _, _ = _solve_nash_core(M_b, allow_scipy=allow_scipy, allow_simplex=allow_simplex)
            w_boot[b] = wb
            e_boot[b] = eb

        ci_lo = np.percentile(w_boot, 2.5, axis=0)
        ci_hi = np.percentile(w_boot, 97.5, axis=0)
        expl_lo = float(np.percentile(e_boot, 2.5))
        expl_hi = float(np.percentile(e_boot, 97.5))
        did_boot = nb
    elif k == 1 and int(n_boot) > 0 and has_boot_data:
        ci_lo = np.ones((1,), dtype=np.float64)
        ci_hi = np.ones((1,), dtype=np.float64)
        expl_lo = 0.0
        expl_hi = 0.0
        did_boot = int(n_boot)

    return NashResult(
        weights=weights,
        ev_vs_nash=ev_vs_nash,
        exploitability=expl,
        game_value=gv,
        solver=solver_name,
        weights_ci_lo=ci_lo,
        weights_ci_hi=ci_hi,
        exploitability_ci_lo=expl_lo,
        exploitability_ci_hi=expl_hi,
        n_boot=did_boot,
        seed=int(seed),
    )


def solve_qre_equilibrium(
    payoff_matrix: Any,
    tau: float = 0.05,
    max_iters: int = 2000,
    tol: float = 1e-10,
) -> NashResult:
    """
    Solves the unique symmetric Quantal Response Equilibrium (logit-QRE) fixed point:
      `p = softmax((M @ p) / tau)`
    on the antisymmetric advantage matrix `M = W - 0.5` where `W[i, j] in [0, 1]`,
    `W[i, j] + W[j, i] = 1.0`, `W[i, i] = 0.5`.

    Uses damped Newton steps with monotone residual line search and a damped fixed-point
    fallback (`p <- (1 - alpha) * p + alpha * softmax((M @ p) / tau)`), verifying
    fixed-point residual `< 1e-8`.
    """
    tau_f = float(tau)
    if not math.isfinite(tau_f) or tau_f <= 0.0:
        raise ValueError(f"QRE temperature tau must be finite and > 0, got {tau!r}")

    W = _validate_and_symmetrize_payoff(payoff_matrix)
    k = W.shape[0]
    if k == 0:
        return NashResult(
            weights=np.empty((0,), dtype=np.float64),
            ev_vs_nash=np.empty((0,), dtype=np.float64),
            exploitability=0.0,
            game_value=0.5,
            solver=f"qre_tau{tau_f:g}",
            eff_support=0.0,
            tau=tau_f,
            fixed_point_residual=0.0,
        )
    if k == 1:
        p1 = np.ones((1,), dtype=np.float64)
        ev1 = np.array([float(W[0, 0])], dtype=np.float64)
        return NashResult(
            weights=p1,
            ev_vs_nash=ev1,
            exploitability=max(0.0, float(ev1[0] - 0.5)),
            game_value=float(ev1[0]),
            solver=f"qre_tau{tau_f:g}",
            eff_support=1.0,
            tau=tau_f,
            fixed_point_residual=0.0,
        )

    M = W - 0.5  # antisymmetric advantage matrix in [-0.5, 0.5]

    def _softmax(z: np.ndarray) -> np.ndarray:
        z_shift = z - float(np.max(z))
        e = np.exp(z_shift)
        return e / float(np.sum(e))

    p = np.full((k,), 1.0 / float(k), dtype=np.float64)
    L_norm = max(float(np.linalg.norm(M, 2)), 1e-6)
    alpha = min(0.5, max(0.05, tau_f / (tau_f + L_norm)))
    eye_k = np.eye(k, dtype=np.float64)
    res = 1.0

    for _ in range(int(max_iters)):
        q = _softmax((M @ p) / tau_f)
        g = q - p
        res = float(np.max(np.abs(g)))
        if res < float(tol):
            break

        # Damped Newton step on F(p) = softmax(M @ p / tau) - p = 0
        # J(p) = (1 / tau) * (diag(q) - outer(q, q)) @ M - I
        J = (1.0 / tau_f) * (q[:, None] * M - np.outer(q, q @ M)) - eye_k
        step_taken = False
        try:
            dp = np.linalg.solve(J, -g)
            step = 1.0
            for _ in range(12):
                p_try = p + step * dp
                if np.all(p_try >= 0.0):
                    s_try = float(np.sum(p_try))
                    if s_try > 0.0:
                        p_try = p_try / s_try
                        q_try = _softmax((M @ p_try) / tau_f)
                        res_try = float(np.max(np.abs(q_try - p_try)))
                        if res_try < res * (1.0 - 1e-4 * step):
                            p = p_try
                            step_taken = True
                            break
                step *= 0.5
        except np.linalg.LinAlgError:
            pass

        if not step_taken:
            p = (1.0 - alpha) * p + alpha * q
            p = np.clip(p, 0.0, None)
            s_p = float(np.sum(p))
            p = (p / s_p) if s_p > 0.0 else np.full((k,), 1.0 / float(k), dtype=np.float64)

    q_final = _softmax((M @ p) / tau_f)
    res = float(np.max(np.abs(q_final - p)))
    if res >= 1e-8:
        raise RuntimeError(
            f"solve_qre_equilibrium failed to converge within {max_iters} iters "
            f"(tau={tau_f:g}, residual={res:.3e} >= 1e-8)"
        )

    p = np.clip(p, 0.0, None)
    p /= float(np.sum(p))
    ev_vs_nash = W @ p
    expl = max(0.0, float(np.max(ev_vs_nash) - 0.5))
    gv = float(np.min(p @ W))
    eff_sup = float(1.0 / np.sum(np.square(p, dtype=np.float64)))

    return NashResult(
        weights=p,
        ev_vs_nash=ev_vs_nash,
        exploitability=expl,
        game_value=gv,
        solver=f"qre_tau{tau_f:g}",
        eff_support=eff_sup,
        tau=tau_f,
        fixed_point_residual=res,
    )


DFA_REF_MEMBER_NAME = "dfa_ref"
DFA_REF_ROLE = "fixed_bot_anchor"


def make_dfa_ref_entry(sim_hash: str) -> Dict[str, Any]:
    """Builds the canonical PSRO population entry for native Rust `DfaReferenceBot`."""
    return {
        "name": DFA_REF_MEMBER_NAME,
        "path": "",
        "sha256": f"rust_bot:dfa_ref_v1:{str(sim_hash).strip()}",
        "generation": 0,
        "is_anchor": True,
        "role": DFA_REF_ROLE,
        "is_fixed_bot": True,
    }


def is_fixed_bot_member(entry: Mapping[str, Any]) -> bool:
    """Returns True iff a population entry is a non-neural fixed Rust bot anchor (e.g. `dfa_ref`)."""
    return bool(entry.get("is_fixed_bot", False)) or (
        str(entry.get("role", "")).strip().lower() == DFA_REF_ROLE
    )


def solve_dual_view_equilibrium(
    population: Sequence[Mapping[str, Any]],
    payoff_matrix: Any,
    *,
    meta_solver: str = "qre",
    qre_tau: float = 0.05,
    n_boot: int = 0,
    seed: int = 0,
    pair_wdl: Optional[Union[Mapping[Tuple[int, int], Tuple[int, int, int]], np.ndarray]] = None,
    pair_seed_scores: Optional[Mapping[Tuple[int, int], Sequence[float]]] = None,
) -> Dict[str, Any]:
    """
    Computes Dual Equilibrium Views over `population` & `payoff_matrix`:
      1. `train_meta` (Full Matrix WITH any `fixed_bot_anchor` like `dfa_ref`):
         Used for main training (`--pfsp-mode nash`) and population ranking —
         breaks single-rusher dominance immediately.
      2. `deploy_qre` (Strictly Neural-Only Submatrix WITHOUT any `fixed_bot_anchor`):
         Used EXCLUSIVELY for Step 3 fresh 85.2M exploiter training & deployable
         exploitability reporting so exploitability is NEVER polluted by a scripted bot.
    """
    M = _validate_and_symmetrize_payoff(payoff_matrix)
    k = M.shape[0]
    if len(population) != k:
        raise ValueError(f"population length {len(population)} != payoff_matrix size {k}")
    names = [str(e["name"]) for e in population]
    ms = str(meta_solver).strip().lower()
    if ms not in ("nash", "qre"):
        raise ValueError(f"Unsupported meta_solver={meta_solver!r} (expected 'nash' or 'qre')")

    full_lp = solve_symmetric_nash(
        M,
        n_boot=int(n_boot),
        seed=int(seed),
        pair_wdl=pair_wdl,
        pair_seed_scores=pair_seed_scores,
    )
    train_meta = solve_qre_equilibrium(M, tau=float(qre_tau)) if ms == "qre" else full_lp

    neural_indices = [i for i, e in enumerate(population) if not is_fixed_bot_member(e)]
    has_fixed_bot = len(neural_indices) < k
    neural_names = [names[i] for i in neural_indices]
    M_neural = M[np.ix_(neural_indices, neural_indices)] if neural_indices else np.empty((0, 0), dtype=np.float64)

    if not has_fixed_bot:
        deploy_lp = full_lp
        deploy_meta = train_meta
    else:
        sub_wdl: Optional[Dict[Tuple[int, int], Tuple[int, int, int]]] = None
        if pair_wdl is not None and not isinstance(pair_wdl, np.ndarray):
            sub_wdl = {}
            for ni, oi in enumerate(neural_indices):
                for nj in range(ni + 1, len(neural_indices)):
                    oj = neural_indices[nj]
                    if (oi, oj) in pair_wdl:
                        sub_wdl[(ni, nj)] = pair_wdl[(oi, oj)]
                    elif (oj, oi) in pair_wdl:
                        t = pair_wdl[(oj, oi)]
                        sub_wdl[(ni, nj)] = (t[2], t[1], t[0])
        sub_seeds: Optional[Dict[Tuple[int, int], Sequence[float]]] = None
        if pair_seed_scores is not None:
            sub_seeds = {}
            for ni, oi in enumerate(neural_indices):
                for nj in range(ni + 1, len(neural_indices)):
                    oj = neural_indices[nj]
                    if (oi, oj) in pair_seed_scores:
                        sub_seeds[(ni, nj)] = pair_seed_scores[(oi, oj)]
                    elif (oj, oi) in pair_seed_scores:
                        sub_seeds[(ni, nj)] = 1.0 - np.asarray(pair_seed_scores[(oj, oi)], dtype=np.float64)
        deploy_lp = solve_symmetric_nash(
            M_neural,
            n_boot=int(n_boot),
            seed=int(seed) + 997,
            pair_wdl=sub_wdl if sub_wdl else None,
            pair_seed_scores=sub_seeds if sub_seeds else None,
        )
        deploy_meta = solve_qre_equilibrium(M_neural, tau=float(qre_tau)) if ms == "qre" else deploy_lp

    return {
        "has_fixed_bot": has_fixed_bot,
        "train_meta": train_meta,
        "train_meta_names": names,
        "train_meta_weights": {nm: float(w) for nm, w in zip(names, train_meta.weights.tolist())},
        "exact_nash_lp": full_lp,
        "deploy_qre": deploy_meta,
        "deploy_qre_names": neural_names,
        "deploy_qre_weights": {nm: float(w) for nm, w in zip(neural_names, deploy_meta.weights.tolist())},
        "deploy_exact_nash_lp": deploy_lp,
        "neural_indices": neural_indices,
        "neural_matrix": M_neural,
    }


def _solve_asymmetric_minimax_mw_both(M_AS: np.ndarray, n_iters: int = 30000) -> Tuple[np.ndarray, np.ndarray]:
    """
    Two-player Regret Matching+ fallback for asymmetric zero-sum minimax:
      min_{p in Delta(S)} max_{a in A} (M_AS @ p)_a
      = max_{q in Delta(A)} min_{s in S} (q @ M_AS)_s
    Returns `(p_defender, q_attacker)`.
    """
    na, ns = M_AS.shape
    reg_p = np.zeros((ns,), dtype=np.float64)
    reg_q = np.zeros((na,), dtype=np.float64)
    avg_p = np.zeros((ns,), dtype=np.float64)
    avg_q = np.zeros((na,), dtype=np.float64)
    p = np.full((ns,), 1.0 / float(ns), dtype=np.float64)
    q = np.full((na,), 1.0 / float(na), dtype=np.float64)
    for it in range(1, int(n_iters) + 1):
        # Defender p minimizes loss_p = q @ M_AS -> utility = -loss_p
        u_p = -(q @ M_AS)
        val_p = float(p @ u_p)
        reg_p = np.maximum(0.0, reg_p + (u_p - val_p))
        sp = float(reg_p.sum())
        p = (reg_p / sp) if sp > 1e-12 else np.full((ns,), 1.0 / float(ns), dtype=np.float64)

        # Attacker q maximizes u_q = M_AS @ p
        u_q = M_AS @ p
        val_q = float(q @ u_q)
        reg_q = np.maximum(0.0, reg_q + (u_q - val_q))
        sq = float(reg_q.sum())
        q = (reg_q / sq) if sq > 1e-12 else np.full((na,), 1.0 / float(na), dtype=np.float64)

        w_it = float(it)
        avg_p += w_it * p
        avg_q += w_it * q
    avg_p = np.clip(avg_p, 0.0, None)
    s_p = float(avg_p.sum())
    p_out = (avg_p / s_p) if s_p > 0.0 else np.full((ns,), 1.0 / float(ns), dtype=np.float64)
    avg_q = np.clip(avg_q, 0.0, None)
    s_q = float(avg_q.sum())
    q_out = (avg_q / s_q) if s_q > 0.0 else np.full((na,), 1.0 / float(na), dtype=np.float64)
    return p_out, q_out


def _solve_asymmetric_minimax_mw(M_AS: np.ndarray, n_iters: int = 30000) -> np.ndarray:
    """
    Two-player Regret Matching+ fallback for asymmetric minimax:
      min_{p in Delta(S)} max_{a in A} (M_AS @ p)_a
    """
    p_out, _ = _solve_asymmetric_minimax_mw_both(M_AS, n_iters=n_iters)
    return p_out


def solve_restricted_minimax_dual_attacker(
    payoff_matrix: np.ndarray,
    eligible_indices: Sequence[int],
    attacker_indices: Optional[Sequence[int]] = None,
    *,
    names: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    Solves the Dual-LP Attacker Equilibrium corresponding to `solve_restricted_minimax_deploy`:
      max_{q in Delta(A), v}  v
      subject to  M_{A, S}^T q >= v * 1_S

    By strong LP duality (von Neumann Minimax Theorem), the optimal attacker value `v*`
    equals the primal defender `minimax_attacker_wr = t*`, and `q*` places exact mass on
    all tight threats (e.g. `exp_r13_self`, `exp_r13_cross`, `r13_s2_jugg`) that jointly
    pin down the restricted defender ensemble.

    Uses the exact Charnes-Cooper transformation (`B = M_{A,S} + shift >= 1`, `z = q / (v + shift)`):
      min_{z >= 0, s >= 0} 1_A^T z  subject to  B^T z - s = 1_S
    solved via pure-NumPy Two-Phase Simplex (`_simplex_min_lp`), with scipy HiGHS & Regret Matching+ fallbacks.
    """
    M = _validate_and_symmetrize_payoff(payoff_matrix)
    k = M.shape[0]
    if k == 0:
        raise ValueError("payoff_matrix must be non-empty")

    S = list(dict.fromkeys(int(i) for i in eligible_indices))
    if not S:
        raise ValueError("eligible_indices must be non-empty")
    for idx in S:
        if idx < 0 or idx >= k:
            raise ValueError(f"eligible index {idx} out of bounds for matrix size {k}")

    if attacker_indices is None:
        A = list(range(k))
    else:
        A = list(dict.fromkeys(int(i) for i in attacker_indices))
        if not A:
            raise ValueError("attacker_indices must be non-empty")
        for idx in A:
            if idx < 0 or idx >= k:
                raise ValueError(f"attacker index {idx} out of bounds for matrix size {k}")

    M_AS = M[np.ix_(A, S)]
    na, ns = M_AS.shape

    if na == 1:
        q_sub = np.ones((1,), dtype=np.float64)
        solver_name = "trivial"
    else:
        shift = 1.0 + max(0.0, float(-np.min(M_AS)))
        B = M_AS + shift  # strictly >= 1.0
        q_sub = None
        solver_name = ""

        # 1. Exact Two-Phase Simplex LP in pure NumPy
        c_lp = np.concatenate((np.ones((na,), dtype=np.float64), np.zeros((ns,), dtype=np.float64)))
        A_eq = np.concatenate((B.T, -np.eye(ns, dtype=np.float64)), axis=1)
        b_eq = np.ones((ns,), dtype=np.float64)
        sol = _simplex_min_lp(c_lp, A_eq, b_eq)
        if sol is not None and float(np.sum(np.clip(sol[:na], 0.0, None))) > 1e-12:
            z = np.clip(sol[:na], 0.0, None)
            z = np.where(z < 1e-12, 0.0, z)
            zsum = float(np.sum(z))
            if zsum > 0.0:
                q_sub = z / zsum
                solver_name = "simplex_lp"

        # 2. Optional scipy HiGHS fallback
        if q_sub is None:
            try:
                from scipy.optimize import linprog  # type: ignore

                res = linprog(
                    c=np.ones((na,), dtype=np.float64),
                    A_ub=-B.T,
                    b_ub=-np.ones((ns,), dtype=np.float64),
                    bounds=(0.0, None),
                    method="highs",
                )
                if res.success and res.x is not None and float(np.sum(res.x)) > 1e-12:
                    z = np.clip(np.asarray(res.x, dtype=np.float64), 0.0, None)
                    z = np.where(z < 1e-12, 0.0, z)
                    zsum = float(np.sum(z))
                    if zsum > 0.0:
                        q_sub = z / zsum
                        solver_name = "scipy_highs"
            except Exception:
                pass

        # 3. Regret Matching+ fallback
        if q_sub is None:
            _, q_mw = _solve_asymmetric_minimax_mw_both(M_AS)
            q_mw = np.where(q_mw < 1e-12, 0.0, q_mw)
            qs = float(np.sum(q_mw))
            q_sub = (q_mw / qs) if qs > 0.0 else np.full((na,), 1.0 / float(na), dtype=np.float64)
            solver_name = "multiplicative_weights"

    attacker_weights = np.zeros((k,), dtype=np.float64)
    for local_a, global_a in enumerate(A):
        attacker_weights[global_a] = float(q_sub[local_a])

    # Expected attacker WR against each eligible defender s in S
    def_losses = q_sub @ M_AS
    best_def_local = int(np.argmin(def_losses))
    best_defender_idx = int(S[best_def_local])
    dual_value = float(def_losses[best_def_local])
    s2 = float(np.sum(np.square(q_sub, dtype=np.float64)))
    eff_support = (1.0 / s2) if s2 > 0.0 else 0.0

    out: Dict[str, Any] = {
        "attacker_weights": attacker_weights,
        "q_star": attacker_weights,
        "weights": attacker_weights,
        "dual_value": dual_value,
        "minimax_attacker_wr": dual_value,
        "best_defender_idx": best_defender_idx,
        "eff_support": eff_support,
        "eligible_indices": list(S),
        "attacker_indices": list(A),
        "defender_losses": def_losses,
        "defender_loss_by_idx": {int(s_i): float(dl) for s_i, dl in zip(S, def_losses.tolist())},
        "solver": solver_name,
    }
    if names is not None:
        labels = [str(nm) for nm in names]
        if len(labels) != k:
            raise ValueError(f"Expected {k} strategy names, got {len(labels)}")
        out["attacker_weights_by_name"] = {labels[i]: float(attacker_weights[i]) for i in range(k)}
        out["weights_by_name"] = dict(out["attacker_weights_by_name"])
        out["defender_loss_by_name"] = {labels[s_i]: float(dl) for s_i, dl in zip(S, def_losses.tolist())}
        out["best_defender_name"] = labels[best_defender_idx]
        out["eligible_names"] = [labels[i] for i in S]
        out["attacker_names"] = [labels[i] for i in A]
    return out


def _apply_simplex_min_floor(weights: np.ndarray, min_floor: float) -> np.ndarray:
    """Projects a probability vector onto `{w >= eff_floor, sum(w) = 1}` via exact water-filling."""
    k = int(weights.shape[0])
    if k == 0:
        return np.empty((0,), dtype=np.float64)
    w_cur = np.clip(np.asarray(weights, dtype=np.float64).copy(), 0.0, None)
    s = float(w_cur.sum())
    w_cur = (w_cur / s) if s > 0.0 else np.full((k,), 1.0 / float(k), dtype=np.float64)
    if float(min_floor) <= 0.0:
        return w_cur

    eff_floor = min(float(min_floor), 1.0 / float(k))
    fixed = np.zeros((k,), dtype=bool)
    for _ in range(k + 1):
        below = (~fixed) & (w_cur < eff_floor - 1e-15)
        if not np.any(below):
            break
        fixed |= below
        rem_mass = 1.0 - float(np.sum(fixed)) * eff_floor
        free = ~fixed
        if not np.any(free) or rem_mass <= 0.0:
            return np.full((k,), 1.0 / float(k), dtype=np.float64)
        free_sum = float(np.sum(w_cur[free]))
        if free_sum <= 1e-15:
            w_cur[free] = rem_mass / float(np.sum(free))
        else:
            w_cur[free] = w_cur[free] * (rem_mass / free_sum)
        w_cur[fixed] = eff_floor
    w_cur /= float(w_cur.sum())
    return w_cur


def solve_blended_train_meta(
    M_full: np.ndarray,
    names: Sequence[str],
    eligible_mask: Sequence[Union[bool, int]],
    *,
    dual_weight: float = 0.70,
    qre_tau: float = 0.12,
    min_floor: float = 0.01,
    attacker_indices: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """
    Computes the Reviewer-#1 Dual-LP + QRE Blended `train_meta` opponent distribution:
      `w_raw = dual_weight * q* + (1 - dual_weight) * QRE(tau=qre_tau)`
    followed by exact simplex minimum floor `min_floor` (water-filling).

    Fixes vanilla QRE's blind spot where a single dominant exploiter absorbs >75% mass and
    starves co-tight threats (e.g. `exp_r13_cross` jumping from ~3.6% to >20%).
    """
    M = _validate_and_symmetrize_payoff(M_full)
    k = M.shape[0]
    labels = [str(nm) for nm in names]
    if len(labels) != k:
        raise ValueError(f"Expected {k} strategy names, got {len(labels)}")
    dw = float(dual_weight)
    if not math.isfinite(dw) or dw < 0.0 or dw > 1.0:
        raise ValueError(f"dual_weight must lie in [0, 1], got {dual_weight!r}")
    mf = float(min_floor)
    if not math.isfinite(mf) or mf < 0.0:
        raise ValueError(f"min_floor must be finite and >= 0, got {min_floor!r}")

    elig_seq = list(eligible_mask)
    if len(elig_seq) == k and all(isinstance(x, (bool, np.bool_)) for x in elig_seq):
        eligible_indices = [i for i, flag in enumerate(elig_seq) if bool(flag)]
    else:
        eligible_indices = [int(i) for i in elig_seq]
    if not eligible_indices:
        raise ValueError("eligible_mask selects no eligible defenders")

    dual_res = solve_restricted_minimax_dual_attacker(
        M,
        eligible_indices=eligible_indices,
        attacker_indices=attacker_indices,
        names=labels,
    )
    q_star = np.asarray(dual_res["attacker_weights"], dtype=np.float64)
    qre_res = solve_qre_equilibrium(M, tau=float(qre_tau))
    p_qre = np.asarray(qre_res.weights, dtype=np.float64)

    w_raw = dw * q_star + (1.0 - dw) * p_qre
    w_raw = np.clip(w_raw, 0.0, None)
    w_raw /= float(np.sum(w_raw))
    w_final = _apply_simplex_min_floor(w_raw, mf)
    s2 = float(np.sum(np.square(w_final, dtype=np.float64)))
    eff_support = (1.0 / s2) if s2 > 0.0 else 0.0

    return {
        "weights": w_final,
        "weights_by_name": {lb: float(w) for lb, w in zip(labels, w_final.tolist())},
        "raw_blended_weights": w_raw,
        "raw_blended_by_name": {lb: float(w) for lb, w in zip(labels, w_raw.tolist())},
        "q_star": q_star,
        "q_star_by_name": {lb: float(q) for lb, q in zip(labels, q_star.tolist())},
        "qre_weights": p_qre,
        "qre_weights_by_name": {lb: float(p) for lb, p in zip(labels, p_qre.tolist())},
        "dual_value": float(dual_res["dual_value"]),
        "dual_weight": dw,
        "qre_tau": float(qre_tau),
        "min_floor": mf,
        "eff_support": eff_support,
        "eligible_indices": list(eligible_indices),
        "eligible_names": [labels[i] for i in eligible_indices],
        "solver": f"blended_dual{dw:g}_qre{float(qre_tau):g}",
        "dual_result": dual_res,
        "qre_result": qre_res,
    }


def _waterfill_bounded_simplex(w: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Exact Euclidean water-filling bisection: x_i = clip(w_i + lam, lo_i, hi_i), sum(x) = 1."""
    l_min = float(np.min(lo - w)) - 1.0
    l_max = float(np.max(hi - w)) + 1.0
    for _ in range(120):
        mid = 0.5 * (l_min + l_max)
        s_mid = float(np.sum(np.clip(w + mid, lo, hi)))
        if s_mid < 1.0:
            l_min = mid
        else:
            l_max = mid
    return np.clip(w + 0.5 * (l_min + l_max), lo, hi)


def project_bounded_simplex(
    w: Union[Sequence[float], np.ndarray],
    lo: Union[float, Sequence[float], np.ndarray],
    hi: Union[float, Sequence[float], np.ndarray],
) -> np.ndarray:
    """
    Projects a non-negative weight vector `w` onto the bounded probability simplex:
      `{x in R^K : sum(x) == 1, lo_i <= x_i <= hi_i}`
    using exact iterative cap-and-floor proportional redistribution (preserving relative
    ratios among unclamped coordinates), with an exact water-filling bisection fallback
    for any degenerate conflict case.

    Raises `ValueError` if inputs are empty, non-finite, shape-mismatched, or infeasible
    (`lo < 0`, `lo > hi`, `sum(lo) > 1 + 1e-9`, or `sum(hi) < 1 - 1e-9`).
    """
    w_arr = np.asarray(w, dtype=np.float64)
    if w_arr.ndim != 1 or w_arr.size == 0:
        raise ValueError(f"w must be a non-empty 1D array, got shape {w_arr.shape}")
    if not np.all(np.isfinite(w_arr)):
        raise ValueError("w contains non-finite values")
    k = int(w_arr.shape[0])

    lo_raw = np.asarray(lo, dtype=np.float64)
    hi_raw = np.asarray(hi, dtype=np.float64)
    if lo_raw.ndim == 0:
        lo_arr = np.full((k,), float(lo_raw), dtype=np.float64)
    elif lo_raw.ndim == 1 and lo_raw.shape == (k,):
        lo_arr = lo_raw.copy()
    else:
        raise ValueError(f"lo must be a scalar or 1D array of shape ({k},), got shape {lo_raw.shape}")
    if hi_raw.ndim == 0:
        hi_arr = np.full((k,), float(hi_raw), dtype=np.float64)
    elif hi_raw.ndim == 1 and hi_raw.shape == (k,):
        hi_arr = hi_raw.copy()
    else:
        raise ValueError(f"hi must be a scalar or 1D array of shape ({k},), got shape {hi_raw.shape}")

    if not np.all(np.isfinite(lo_arr)) or not np.all(np.isfinite(hi_arr)):
        raise ValueError("lo and hi must contain finite values")
    if np.any(lo_arr < -1e-12):
        raise ValueError(f"Lower bounds lo must be >= 0, got min(lo)={float(np.min(lo_arr)):.6g}")
    lo_arr = np.maximum(lo_arr, 0.0)
    if np.any(lo_arr > hi_arr + 1e-12):
        bad = int(np.flatnonzero(lo_arr > hi_arr + 1e-12)[0])
        raise ValueError(f"Infeasible bounds at index {bad}: lo={lo_arr[bad]:.6g} > hi={hi_arr[bad]:.6g}")
    hi_arr = np.maximum(hi_arr, lo_arr)

    sum_lo = float(np.sum(lo_arr))
    sum_hi = float(np.sum(hi_arr))
    if sum_lo > 1.0 + 1e-9:
        raise ValueError(f"Infeasible bounded simplex: sum(lo)={sum_lo:.9f} > 1.0")
    if sum_hi < 1.0 - 1e-9:
        raise ValueError(f"Infeasible bounded simplex: sum(hi)={sum_hi:.9f} < 1.0")

    if sum_lo >= 1.0 - 1e-12:
        return (lo_arr / sum_lo) if abs(sum_lo - 1.0) > 1e-15 else lo_arr.copy()
    if sum_hi <= 1.0 + 1e-12:
        return (hi_arr / sum_hi) if abs(sum_hi - 1.0) > 1e-15 else hi_arr.copy()

    w_pos = np.clip(w_arr, 0.0, None)
    w_sum = float(np.sum(w_pos))
    w_base = (w_pos / w_sum) if w_sum > 0.0 else np.full((k,), 1.0 / float(k), dtype=np.float64)

    x = w_base.copy()
    fixed = np.zeros((k,), dtype=bool)
    for _ in range(2 * k + 8):
        free = ~fixed
        below = free & (x < lo_arr - 1e-15)
        above = free & (x > hi_arr + 1e-15)
        if not np.any(below) and not np.any(above):
            break

        fixed_tent = fixed | below | above
        free_tent = ~fixed_tent
        pinned_sum = (
            float(np.sum(x[fixed]))
            + float(np.sum(lo_arr[below]))
            + float(np.sum(hi_arr[above]))
        )
        rem_tent = 1.0 - pinned_sum
        lo_free_sum = float(np.sum(lo_arr[free_tent])) if np.any(free_tent) else 0.0
        hi_free_sum = float(np.sum(hi_arr[free_tent])) if np.any(free_tent) else 0.0

        if lo_free_sum - 1e-12 <= rem_tent <= hi_free_sum + 1e-12:
            x[below] = lo_arr[below]
            x[above] = hi_arr[above]
            fixed = fixed_tent
        elif rem_tent > hi_free_sum + 1e-12 and np.any(above):
            x[above] = hi_arr[above]
            fixed |= above
        elif rem_tent < lo_free_sum - 1e-12 and np.any(below):
            x[below] = lo_arr[below]
            fixed |= below
        else:
            break

        free = ~fixed
        if not np.any(free):
            break
        rem = 1.0 - float(np.sum(x[fixed]))
        s_free = float(np.sum(w_base[free]))
        if s_free > 1e-15:
            x[free] = w_base[free] * (rem / s_free)
        else:
            x[free] = rem / float(np.sum(free))

    valid = (
        bool(np.all(x >= lo_arr - 1e-12))
        and bool(np.all(x <= hi_arr + 1e-12))
        and abs(float(np.sum(x)) - 1.0) <= 1e-12
    )
    if valid:
        x = np.clip(x, lo_arr, hi_arr)
        err = 1.0 - float(np.sum(x))
        if abs(err) > 1e-15:
            slack = (hi_arr - x) if err > 0.0 else (x - lo_arr)
            s_slack = float(np.sum(slack))
            if s_slack > 1e-15:
                x = np.clip(x + err * (slack / s_slack), lo_arr, hi_arr)
        if abs(float(np.sum(x)) - 1.0) <= 1e-12:
            return x

    return _waterfill_bounded_simplex(w_base, lo_arr, hi_arr)


def solve_capped_anchored_train_meta(
    payoff_matrix: np.ndarray,
    names: Sequence[str],
    eligible_mask: Sequence[Union[bool, int]],
    *,
    dual_weight: float = 0.50,
    qre_tau: float = 0.14,
    single_cap: float = 0.32,
    min_floor: float = 0.02,
    explicit_floors: Optional[Mapping[str, float]] = None,
    attacker_indices: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """
    Computes the R16 Reviewer-#1 Capped & Anchored Blended `train_meta` distribution:
      1. Computes unclipped blend `raw = dual_weight * q* + (1 - dual_weight) * QRE(tau=qre_tau)`
         using `solve_restricted_minimax_dual_attacker` and `solve_qre_equilibrium`.
      2. Builds per-opponent bounds `lo_i = max(min_floor, explicit_floors.get(name_i, 0.0))`
         and `hi_i = single_cap`.
      3. Projects `raw` onto the bounded simplex via `project_bounded_simplex(raw, lo, hi)`.

    Prevents a Condorcet-dominant exploiter (e.g. `exp_r15_cross`) from absorbing >50% of
    training mass while guaranteeing non-zero anchor floors on orthogonal counter-archetypes
    (e.g. `r12_s1`, `exp_r15_self`, `r15_s4_early`, `exp_r14_end_diag`, `r15_s3_tempo`).
    """
    M = _validate_and_symmetrize_payoff(payoff_matrix)
    k = M.shape[0]
    if k == 0:
        raise ValueError("payoff_matrix must be non-empty")
    labels = [str(nm) for nm in names]
    if len(labels) != k:
        raise ValueError(f"Expected {k} strategy names, got {len(labels)}")

    dw = float(dual_weight)
    if not math.isfinite(dw) or dw < 0.0 or dw > 1.0:
        raise ValueError(f"dual_weight must lie in [0, 1], got {dual_weight!r}")
    cap = float(single_cap)
    if not math.isfinite(cap) or cap <= 0.0 or cap > 1.0:
        raise ValueError(f"single_cap must lie in (0, 1], got {single_cap!r}")
    mf = float(min_floor)
    if not math.isfinite(mf) or mf < 0.0 or mf > 1.0:
        raise ValueError(f"min_floor must lie in [0, 1], got {min_floor!r}")

    elig_seq = list(eligible_mask)
    if len(elig_seq) == k and all(isinstance(x, (bool, np.bool_)) for x in elig_seq):
        eligible_indices = [i for i, flag in enumerate(elig_seq) if bool(flag)]
    else:
        eligible_indices = [int(i) for i in elig_seq]
    if not eligible_indices:
        raise ValueError("eligible_mask selects no eligible defenders")

    label_set = set(labels)
    active_explicit_floors: Dict[str, float] = {}
    if explicit_floors is not None:
        for raw_nm, raw_fl in explicit_floors.items():
            nm_s = str(raw_nm)
            fl_v = float(raw_fl)
            if not math.isfinite(fl_v) or fl_v < 0.0 or fl_v > 1.0:
                raise ValueError(f"explicit_floors[{nm_s!r}] must lie in [0, 1], got {raw_fl!r}")
            if nm_s in label_set:
                active_explicit_floors[nm_s] = fl_v

    lo = np.array([max(mf, active_explicit_floors.get(lb, 0.0)) for lb in labels], dtype=np.float64)
    hi = np.full((k,), cap, dtype=np.float64)

    dual_res = solve_restricted_minimax_dual_attacker(
        M,
        eligible_indices=eligible_indices,
        attacker_indices=attacker_indices,
        names=labels,
    )
    q_star = np.asarray(dual_res["attacker_weights"], dtype=np.float64)
    qre_res = solve_qre_equilibrium(M, tau=float(qre_tau))
    p_qre = np.asarray(qre_res.weights, dtype=np.float64)

    w_raw = dw * q_star + (1.0 - dw) * p_qre
    w_raw = np.clip(w_raw, 0.0, None)
    w_raw /= float(np.sum(w_raw))

    w_final = project_bounded_simplex(w_raw, lo, hi)
    s2 = float(np.sum(np.square(w_final, dtype=np.float64)))
    eff_support = (1.0 / s2) if s2 > 0.0 else 0.0

    clamped_high_names = [
        lb for lb, w_i, hi_i in zip(labels, w_final.tolist(), hi.tolist()) if w_i >= hi_i - 1e-9
    ]
    clamped_low_names = [
        lb for lb, w_i, lo_i in zip(labels, w_final.tolist(), lo.tolist()) if w_i <= lo_i + 1e-9
    ]

    raw_by_name = {lb: float(w) for lb, w in zip(labels, w_raw.tolist())}
    q_star_by_name = {lb: float(q) for lb, q in zip(labels, q_star.tolist())}
    qre_by_name = {lb: float(p) for lb, p in zip(labels, p_qre.tolist())}

    return {
        "weights": w_final,
        "weights_by_name": {lb: float(w) for lb, w in zip(labels, w_final.tolist())},
        "raw_blend_weights": w_raw,
        "raw_blend_weights_by_name": dict(raw_by_name),
        "raw_blended_weights": w_raw,
        "raw_blended_by_name": dict(raw_by_name),
        "dual_attacker_weights": q_star,
        "dual_attacker_weights_by_name": dict(q_star_by_name),
        "q_star": q_star,
        "q_star_by_name": dict(q_star_by_name),
        "qre_weights": p_qre,
        "qre_weights_by_name": qre_by_name,
        "dual_value": float(dual_res["dual_value"]),
        "dual_weight": dw,
        "qre_tau": float(qre_tau),
        "single_cap": cap,
        "min_floor": mf,
        "explicit_floors": dict(active_explicit_floors),
        "lower_bounds": lo,
        "upper_bounds": hi,
        "lower_bounds_by_name": {lb: float(v) for lb, v in zip(labels, lo.tolist())},
        "upper_bounds_by_name": {lb: float(v) for lb, v in zip(labels, hi.tolist())},
        "clamped_high_names": clamped_high_names,
        "clamped_low_names": clamped_low_names,
        "eff_support": eff_support,
        "eligible_indices": list(eligible_indices),
        "eligible_names": [labels[i] for i in eligible_indices],
        "solver": f"capped_anchored_dual{dw:g}_qre{float(qre_tau):g}_cap{cap:g}",
        "dual_result": dual_res,
        "qre_result": qre_res,
    }


def solve_restricted_minimax_deploy(
    payoff_matrix: np.ndarray,
    eligible_indices: Sequence[int],
    attacker_indices: Optional[Sequence[int]] = None,
    *,
    names: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    Solves the Asymmetric Restricted-Support Minimax Deployment LP:
      min_{p in Delta(S), t}  t
      subject to  M_{A, S} p <= t * 1
    where `S = eligible_indices` (vetted generalist defenders) and
    `A = attacker_indices` (e.g. ALL neural policies including unrestricted `--mode 0` exploiters).

    Also solves the exact dual attacker LP (`attacker_weights` / `q_star`) and verifies strong duality.

    Uses the exact Charnes-Cooper transformation (`B = M_{A,S} + shift >= 1`, `y = p / (t + shift)`):
      min_{y >= 0, s >= 0} -1^T y  subject to  B y + s = 1
    solved via pure-NumPy Two-Phase Simplex (`_simplex_min_lp`), with Regret Matching+ fallback.
    """
    M = _validate_and_symmetrize_payoff(payoff_matrix)
    k = M.shape[0]
    if k == 0:
        raise ValueError("payoff_matrix must be non-empty")

    S = list(dict.fromkeys(int(i) for i in eligible_indices))
    if not S:
        raise ValueError("eligible_indices must be non-empty")
    for idx in S:
        if idx < 0 or idx >= k:
            raise ValueError(f"eligible index {idx} out of bounds for matrix size {k}")

    if attacker_indices is None:
        A = list(range(k))
    else:
        A = list(dict.fromkeys(int(i) for i in attacker_indices))
        if not A:
            raise ValueError("attacker_indices must be non-empty")
        for idx in A:
            if idx < 0 or idx >= k:
                raise ValueError(f"attacker index {idx} out of bounds for matrix size {k}")

    M_AS = M[np.ix_(A, S)]
    na, ns = M_AS.shape

    if ns == 1:
        p_sub = np.ones((1,), dtype=np.float64)
        solver_name = "trivial"
    else:
        shift = 1.0 + max(0.0, float(-np.min(M_AS)))
        B = M_AS + shift  # strictly >= 1.0
        c_lp = np.concatenate((-np.ones((ns,), dtype=np.float64), np.zeros((na,), dtype=np.float64)))
        A_eq = np.concatenate((B, np.eye(na, dtype=np.float64)), axis=1)
        b_eq = np.ones((na,), dtype=np.float64)
        sol = _simplex_min_lp(c_lp, A_eq, b_eq)
        if sol is not None and float(np.sum(np.clip(sol[:ns], 0.0, None))) > 1e-12:
            y = np.clip(sol[:ns], 0.0, None)
            y = np.where(y < 1e-12, 0.0, y)
            ysum = float(np.sum(y))
            p_sub = (y / ysum) if ysum > 0.0 else np.full((ns,), 1.0 / float(ns), dtype=np.float64)
            solver_name = "simplex_lp"
        else:
            p_sub = _solve_asymmetric_minimax_mw(M_AS)
            p_sub = np.where(p_sub < 1e-12, 0.0, p_sub)
            ps = float(np.sum(p_sub))
            p_sub = (p_sub / ps) if ps > 0.0 else np.full((ns,), 1.0 / float(ns), dtype=np.float64)
            solver_name = "multiplicative_weights"

    weights = np.zeros((k,), dtype=np.float64)
    for local_i, global_i in enumerate(S):
        weights[global_i] = float(p_sub[local_i])

    att_wrs = M_AS @ p_sub
    worst_local = int(np.argmax(att_wrs))
    worst_attacker_idx = int(A[worst_local])
    minimax_attacker_wr = float(att_wrs[worst_local])
    s2 = float(np.sum(np.square(p_sub, dtype=np.float64)))
    eff_support = (1.0 / s2) if s2 > 0.0 else 0.0

    dual_res = solve_restricted_minimax_dual_attacker(
        M,
        eligible_indices=S,
        attacker_indices=A,
        names=names,
    )
    q_star = np.asarray(dual_res["attacker_weights"], dtype=np.float64)
    dual_val = float(dual_res["dual_value"])

    out: Dict[str, Any] = {
        "weights": weights,
        "attacker_weights": q_star,
        "q_star": q_star,
        "dual_value": dual_val,
        "duality_gap": abs(minimax_attacker_wr - dual_val),
        "minimax_attacker_wr": minimax_attacker_wr,
        "worst_attacker_idx": worst_attacker_idx,
        "eff_support": eff_support,
        "eligible_indices": list(S),
        "attacker_indices": list(A),
        "attacker_wrs": att_wrs,
        "attacker_wr_by_idx": {int(a_i): float(wr) for a_i, wr in zip(A, att_wrs.tolist())},
        "solver": solver_name,
    }
    if names is not None:
        labels = [str(nm) for nm in names]
        if len(labels) != k:
            raise ValueError(f"Expected {k} strategy names, got {len(labels)}")
        out["weights_by_name"] = {labels[i]: float(weights[i]) for i in range(k)}
        out["attacker_weights_by_name"] = {labels[i]: float(q_star[i]) for i in range(k)}
        out["attacker_wr_by_name"] = {labels[a_i]: float(wr) for a_i, wr in zip(A, att_wrs.tolist())}
        out["worst_attacker_name"] = labels[worst_attacker_idx]
        out["eligible_names"] = [labels[i] for i in S]
        out["attacker_names"] = [labels[i] for i in A]
    return out


def _normalize_basin_eps_vec(
    eps: Union[float, Sequence[float], np.ndarray],
    nb: int,
) -> np.ndarray:
    """Normalizes a scalar or length-`nb` per-basin floor specification to a 1D float64 vector."""
    arr = np.asarray(eps, dtype=np.float64)
    if arr.ndim == 0:
        out = np.full((nb,), float(arr), dtype=np.float64)
    elif arr.ndim == 1 and arr.shape == (nb,):
        out = arr.astype(np.float64, copy=True)
    else:
        raise ValueError(f"eps must be a scalar or 1D sequence of length {nb}, got shape {arr.shape}")
    if out.size > 0 and not np.all(np.isfinite(out)):
        raise ValueError("eps contains non-finite values")
    if out.size > 0 and np.any(out < -1e-12):
        raise ValueError(f"eps floors must be >= 0, got min={float(np.min(out)):.6g}")
    return np.maximum(out, 0.0)


def _solve_basin_floored_fw_fallback(
    M_AS: np.ndarray,
    active_groups_local: Sequence[Sequence[int]],
    eps: Union[float, Sequence[float], np.ndarray],
    n_iters: int = 3000,
) -> Optional[np.ndarray]:
    """
    Pure-NumPy Frank-Wolfe fallback for the basin-floored minimax LP over disjoint basins:
      min_{p in Delta(S)} max_{a in A} (M_AS @ p)_a
      subject to sum_{j in G_b} p_j >= eps_b  for all b.

    Uses the exact linear minimization oracle (LMO) on the basin-floored simplex over a
    smooth LogSumExp surrogate of `max_a (M_AS @ p)_a`. Every iterate is strictly feasible.
    """
    _, ns = M_AS.shape
    nb = len(active_groups_local)
    eps_vec = _normalize_basin_eps_vec(eps, nb)
    pos_pairs = [
        (list(grp), float(eb))
        for grp, eb in zip(active_groups_local, eps_vec.tolist())
        if float(eb) > 0.0
    ]
    all_members = [j for grp, _ in pos_pairs for j in grp]
    if len(all_members) != len(set(all_members)):
        return None
    rem_mass = 1.0 - float(sum(eb for _, eb in pos_pairs))
    if rem_mass < -1e-12:
        return None
    rem_mass = max(0.0, rem_mass)

    # Feasible interior initialization
    p = np.zeros((ns,), dtype=np.float64)
    for grp, eb in pos_pairs:
        g_arr = np.asarray(grp, dtype=np.int64)
        p[g_arr] += eb / float(g_arr.size)
    p += rem_mass / float(ns)

    best_p = p.copy()
    best_v = float(np.max(M_AS @ p))

    for t in range(int(n_iters)):
        # Smoothly sharpen temperature tau from 0.05 -> 0.002
        frac = float(t) / float(max(1, int(n_iters) - 1))
        tau = 0.05 * ((0.002 / 0.05) ** frac)
        u = M_AS @ p
        u_max = float(np.max(u))
        if u_max < best_v:
            best_v = u_max
            best_p = p.copy()

        z = (u - u_max) / tau
        e = np.exp(np.clip(z, -60.0, 0.0))
        q = e / float(np.sum(e))
        grad = q @ M_AS  # shape (ns,)

        # Exact LMO over disjoint-basin-floored simplex
        s = np.zeros((ns,), dtype=np.float64)
        for grp, eb in pos_pairs:
            best_j = min(grp, key=lambda j: float(grad[j]))
            s[best_j] += eb
        global_best_j = int(np.argmin(grad))
        s[global_best_j] += rem_mass

        gamma = 2.0 / float(t + 2)
        p = (1.0 - gamma) * p + gamma * s

    final_v = float(np.max(M_AS @ p))
    if final_v < best_v:
        best_p = p
    best_p = np.clip(best_p, 0.0, None)
    ps = float(np.sum(best_p))
    return (best_p / ps) if ps > 0.0 else None


def _solve_basin_floored_lp_once(
    M_AS: np.ndarray,
    active_groups_local: Sequence[Sequence[int]],
    eps: Union[float, Sequence[float], np.ndarray],
    *,
    allow_scipy: bool = True,
    allow_simplex: bool = True,
) -> Tuple[Optional[np.ndarray], Optional[float], str]:
    """
    Solves the exact basin-floored minimax LP for a fixed scalar floor `eps >= 0` or
    per-basin floor vector `eps_vec >= 0`:
      min_{p in Delta(S), v}  v
      subject to  M_AS @ p <= v * 1_na
                  sum_{j in G_b} p_j >= eps_b   for every active basin G_b.

    Tries:
      1. `scipy.optimize.linprog(..., method="highs")` if available,
      2. Pure-NumPy exact Two-Phase Simplex (`_simplex_min_lp`),
      3. Pure-NumPy Frank-Wolfe LMO fallback on disjoint basins.
    Returns `(p_sub, v, solver_name)` or `(None, None, "infeasible")`.
    """
    na, ns = M_AS.shape
    nb = len(active_groups_local)
    eps_vec = _normalize_basin_eps_vec(eps, nb)
    pos_pairs = [
        (list(grp), float(eb))
        for grp, eb in zip(active_groups_local, eps_vec.tolist())
        if float(eb) > 0.0
    ]
    nb_eff = len(pos_pairs)

    def _validate_sol(raw_p: np.ndarray) -> Optional[Tuple[np.ndarray, float]]:
        p_c = np.clip(np.asarray(raw_p, dtype=np.float64).reshape(-1), 0.0, None)
        if p_c.shape != (ns,):
            return None
        p_c = np.where(p_c < 1e-12, 0.0, p_c)
        s_p = float(np.sum(p_c))
        if s_p <= 1e-12:
            return None
        p_c = p_c / s_p
        for grp, eb in pos_pairs:
            if float(np.sum(p_c[grp])) < eb - 1e-7:
                return None
        v_c = float(np.max(M_AS @ p_c))
        return p_c, v_c

    # 1. Exact LP via scipy HiGHS (if installed)
    if allow_scipy:
        try:
            from scipy.optimize import linprog  # type: ignore

            c = np.zeros((ns + 1,), dtype=np.float64)
            c[ns] = 1.0
            A_ub = np.zeros((na + nb_eff, ns + 1), dtype=np.float64)
            b_ub = np.zeros((na + nb_eff,), dtype=np.float64)
            A_ub[:na, :ns] = M_AS
            A_ub[:na, ns] = -1.0
            for b_i, (grp, eb) in enumerate(pos_pairs):
                for loc_j in grp:
                    A_ub[na + b_i, loc_j] = -1.0
                b_ub[na + b_i] = -eb
            A_eq = np.zeros((1, ns + 1), dtype=np.float64)
            A_eq[0, :ns] = 1.0
            b_eq = np.array([1.0], dtype=np.float64)
            bounds = [(0.0, None)] * ns + [(None, None)]
            res = linprog(c=c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
            if res.success and res.x is not None:
                val = _validate_sol(res.x[:ns])
                if val is not None:
                    return val[0], val[1], "scipy_highs"
            elif int(getattr(res, "status", -1)) == 2:
                return None, None, "infeasible"
        except ImportError:
            pass
        except Exception:
            pass

    # 2. Exact Two-Phase Simplex LP in pure NumPy
    # Variable substitution u = v + 1.0 >= 1.0 guarantees strictly positive RHS b_eq > 0:
    #   -M_AS @ p + u * 1_na - s_att = 1_na
    #    1_ns^T p                    = 1.0
    #    G @ p               - s_bas = eps_vec
    if allow_simplex:
        n_vars = ns + 1 + na + nb_eff
        m_rows = na + 1 + nb_eff
        A_eq = np.zeros((m_rows, n_vars), dtype=np.float64)
        b_eq = np.zeros((m_rows,), dtype=np.float64)
        A_eq[:na, :ns] = -M_AS
        A_eq[:na, ns] = 1.0
        A_eq[:na, ns + 1 : ns + 1 + na] = -np.eye(na, dtype=np.float64)
        b_eq[:na] = 1.0
        A_eq[na, :ns] = 1.0
        b_eq[na] = 1.0
        for b_i, (grp, eb) in enumerate(pos_pairs):
            for loc_j in grp:
                A_eq[na + 1 + b_i, loc_j] = 1.0
            A_eq[na + 1 + b_i, ns + 1 + na + b_i] = -1.0
            b_eq[na + 1 + b_i] = eb
        c_lp = np.zeros((n_vars,), dtype=np.float64)
        c_lp[ns] = 1.0
        sol = _simplex_min_lp(c_lp, A_eq, b_eq)
        if sol is not None:
            val = _validate_sol(sol[:ns])
            if val is not None:
                return val[0], val[1], "simplex_lp"

    # 3. Pure-NumPy Frank-Wolfe fallback (disjoint basins)
    p_fw = _solve_basin_floored_fw_fallback(M_AS, active_groups_local, eps_vec)
    if p_fw is not None:
        val = _validate_sol(p_fw)
        if val is not None:
            return val[0], val[1], "frank_wolfe"

    return None, None, "infeasible"


def solve_basin_floored_deploy_minimax(
    payoff_matrix: np.ndarray,
    eligible_indices: Sequence[int],
    basin_groups: Mapping[str, Sequence[int]],
    *,
    min_basin_weight: float = 0.10,
    min_basin_weights: Optional[Mapping[str, float]] = None,
    hard_basins: Optional[Sequence[str]] = None,
    max_penalty_pp: float = 2.0,
    attacker_indices: Optional[Sequence[int]] = None,
    names: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    Solves the Targeted Orthogonal Basin-Floor Restricted-Support Minimax Deployment LP:
      min_{p in Delta(S), v}  v
      subject to  M_{A, S} p <= v * 1_A
                  sum_{i in G_b} p_i >= req_floor[b]   for every active orthogonal basin G_b

    Supports both uniform scalar floors (`min_basin_weight`) and asymmetric per-basin floors
    (`min_basin_weights`) with non-negotiable `hard_basins`:
      1. Solves the exact unconstrained LP `solve_restricted_minimax_deploy(...)`.
      2. Fast path: if the unconstrained solution already satisfies `sum_{i in G_b} p_i >= req_floor[b] - 1e-9`
         for every active basin, returns it directly (`basin_floor_applied=False, lp_penalty_pp=0.0`).
      3. Solves the exact LP at full per-basin floors `req_floor`.
      4. If `(v_full - v_base) * 100.0 <= max_penalty_pp`, returns it directly (`effective_soft_scale=1.0`).
      5. Otherwise, if `hard_basins` contains any active basins:
         - Solves the hard-only LP (`req_floor[b]` for hard basins, `0.0` for soft basins).
         - If even hard-only exceeds `max_penalty_pp`, preserves the exact hard-only LP solution
           WITHOUT squeezing hard basins below their floors (`hard_basins_exceeded_cap=True`,
           `effective_soft_scale=0.0`).
         - Otherwise runs a 20-step exact binary search on `alpha in [0.0, 1.0]` scaling ONLY
           soft basins (`alpha * req_floor[b]`) while keeping hard basins fixed at `req_floor[b]`.
      6. If `hard_basins` is empty, runs a 20-step exact binary search on `alpha in [0.0, 1.0]`
         scaling all `req_floor[b]` proportionally by `alpha` (reducing identically to the scalar
         `eps` binary search when `min_basin_weights is None`).

    Raises `ValueError` if any floor or penalty bound is invalid or infeasible.
    """
    M = _validate_and_symmetrize_payoff(payoff_matrix)
    k = M.shape[0]
    if k == 0:
        raise ValueError("payoff_matrix must be non-empty")

    S = list(dict.fromkeys(int(i) for i in eligible_indices))
    if not S:
        raise ValueError("eligible_indices must be non-empty")
    for idx in S:
        if idx < 0 or idx >= k:
            raise ValueError(f"eligible index {idx} out of bounds for matrix size {k}")

    if attacker_indices is None:
        A = list(range(k))
    else:
        A = list(dict.fromkeys(int(i) for i in attacker_indices))
        if not A:
            raise ValueError("attacker_indices must be non-empty")
        for idx in A:
            if idx < 0 or idx >= k:
                raise ValueError(f"attacker index {idx} out of bounds for matrix size {k}")

    labels: Optional[List[str]] = None
    if names is not None:
        labels = [str(nm) for nm in names]
        if len(labels) != k:
            raise ValueError(f"Expected {k} strategy names, got {len(labels)}")

    eps_req = float(min_basin_weight)
    if not math.isfinite(eps_req) or eps_req < 0.0 or eps_req > 1.0:
        raise ValueError(f"min_basin_weight must lie in [0, 1], got {min_basin_weight!r}")
    cap_pp = float(max_penalty_pp)
    if not math.isfinite(cap_pp) or cap_pp < 0.0:
        raise ValueError(f"max_penalty_pp must be finite and >= 0, got {max_penalty_pp!r}")

    mbw_norm: Optional[Dict[str, float]] = None
    if min_basin_weights is not None:
        mbw_norm = {}
        for raw_b, raw_v in min_basin_weights.items():
            b_k = str(raw_b)
            v_f = float(raw_v)
            if not math.isfinite(v_f) or v_f < 0.0 or v_f > 1.0:
                raise ValueError(f"min_basin_weights[{b_k!r}] must lie in [0, 1], got {raw_v!r}")
            mbw_norm[b_k] = v_f

    eligible_set = set(S)
    global_to_local = {g_i: l_i for l_i, g_i in enumerate(S)}
    active_basins_global: Dict[str, List[int]] = {}
    active_basins_local: Dict[str, List[int]] = {}
    for raw_name, raw_idxs in (basin_groups or {}).items():
        b_name = str(raw_name)
        dedup_valid: List[int] = []
        seen_b: set[int] = set()
        for raw_i in raw_idxs:
            idx = int(raw_i)
            if idx < 0 or idx >= k:
                raise ValueError(f"basin '{b_name}' index {idx} out of bounds for matrix size {k}")
            if idx in eligible_set and idx not in seen_b:
                seen_b.add(idx)
                dedup_valid.append(idx)
        if dedup_valid:
            active_basins_global[b_name] = dedup_valid
            active_basins_local[b_name] = [global_to_local[idx] for idx in dedup_valid]

    basin_order = list(active_basins_local.keys())
    nb = len(basin_order)

    req_floors: Dict[str, float] = {
        b_name: (float(mbw_norm.get(b_name, eps_req)) if mbw_norm is not None else eps_req)
        for b_name in basin_order
    }

    if hard_basins is None:
        hard_raw: List[str] = []
    elif isinstance(hard_basins, str):
        hard_raw = [hard_basins]
    else:
        hard_raw = [str(b) for b in hard_basins]
    hard_set = {b for b in hard_raw if b in active_basins_local}
    active_hard_basins = list(dict.fromkeys(b for b in hard_raw if b in active_basins_local))

    if nb > 0:
        pos_basins = [b for b in basin_order if req_floors[b] > 0.0]
        sum_req = float(sum(req_floors[b] for b in pos_basins))
        if pos_basins:
            all_local = [j for b in pos_basins for j in active_basins_local[b]]
            is_disjoint = len(all_local) == len(set(all_local))
            if is_disjoint and sum_req > 1.0 + 1e-9:
                raise ValueError(
                    f"Infeasible basin floor: sum of requested floors across {len(pos_basins)} "
                    f"disjoint active basins = {sum_req:.6f} > 1.0 ({req_floors})"
                )

    # Step 1: Exact unconstrained restricted-support minimax LP
    base = solve_restricted_minimax_deploy(M, eligible_indices=S, attacker_indices=A, names=labels)
    v_base = float(base["minimax_attacker_wr"])
    w_base = np.asarray(base["weights"], dtype=np.float64)
    p_base_sub = np.array([w_base[g_i] for g_i in S], dtype=np.float64)

    def _build_output(
        p_sub: np.ndarray,
        solver_name: str,
        *,
        basin_floor_applied: bool,
        effective_floors: Mapping[str, float],
        hard_exceeded: bool,
        soft_scale: float,
        base_passthrough: Optional[Dict[str, Any]] = None,
        diagnostic_note: Optional[str] = None,
    ) -> Dict[str, Any]:
        weights = np.zeros((k,), dtype=np.float64)
        for loc_i, glob_i in enumerate(S):
            weights[glob_i] = float(p_sub[loc_i])
        M_AS_local = M[np.ix_(A, S)]
        att_wrs = M_AS_local @ p_sub
        worst_local = int(np.argmax(att_wrs))
        worst_attacker_idx = int(A[worst_local])
        minimax_wr = float(att_wrs[worst_local])
        s2 = float(np.sum(np.square(p_sub, dtype=np.float64)))
        eff_support = (1.0 / s2) if s2 > 0.0 else 0.0
        lp_penalty_pp = 0.0 if not basin_floor_applied else max(0.0, (minimax_wr - v_base) * 100.0)
        basin_weights = {
            b_name: float(np.sum(weights[g_idxs])) for b_name, g_idxs in active_basins_global.items()
        }
        eff_floors_dict = {b_name: float(effective_floors[b_name]) for b_name in basin_order}
        eff_min_scalar = float(min(eff_floors_dict.values())) if eff_floors_dict else float(eps_req)

        out: Dict[str, Any] = {
            "weights": weights,
            "minimax_attacker_wr": minimax_wr,
            "worst_attacker_idx": worst_attacker_idx,
            "eff_support": eff_support,
            "eligible_indices": list(S),
            "attacker_indices": list(A),
            "attacker_wrs": att_wrs,
            "attacker_wr_by_idx": {int(a_i): float(wr) for a_i, wr in zip(A, att_wrs.tolist())},
            "unconstrained_minimax_attacker_wr": v_base,
            "lp_penalty_pp": float(lp_penalty_pp),
            "basin_floor_applied": bool(basin_floor_applied),
            "requested_min_basin_weight": float(eps_req),
            "effective_min_basin_weight": eff_min_scalar,
            "requested_basin_floors": {b_name: float(req_floors[b_name]) for b_name in basin_order},
            "effective_basin_floors": eff_floors_dict,
            "hard_basins": list(active_hard_basins),
            "hard_basins_exceeded_cap": bool(hard_exceeded),
            "effective_soft_scale": float(soft_scale),
            "max_penalty_pp": float(cap_pp),
            "basin_weights": basin_weights,
            "active_basin_groups": {b_name: list(g_idxs) for b_name, g_idxs in active_basins_global.items()},
            "solver": str(solver_name),
        }
        if diagnostic_note is not None:
            out["diagnostic_note"] = str(diagnostic_note)
        if base_passthrough is not None:
            out["attacker_weights"] = base_passthrough["attacker_weights"]
            out["q_star"] = base_passthrough["q_star"]
            out["dual_value"] = float(base_passthrough["dual_value"])
            out["duality_gap"] = float(base_passthrough["duality_gap"])
        if labels is not None:
            out["weights_by_name"] = {labels[i]: float(weights[i]) for i in range(k)}
            out["attacker_wr_by_name"] = {labels[a_i]: float(wr) for a_i, wr in zip(A, att_wrs.tolist())}
            out["worst_attacker_name"] = labels[worst_attacker_idx]
            out["eligible_names"] = [labels[i] for i in S]
            out["attacker_names"] = [labels[i] for i in A]
            out["active_basin_names"] = {
                b_name: [labels[i] for i in g_idxs] for b_name, g_idxs in active_basins_global.items()
            }
            if base_passthrough is not None and "attacker_weights_by_name" in base_passthrough:
                out["attacker_weights_by_name"] = dict(base_passthrough["attacker_weights_by_name"])
        return out

    # Step 2: Fast path if no positive basin floors or unconstrained LP already satisfies every active basin floor
    if nb == 0 or all(v <= 0.0 for v in req_floors.values()):
        return _build_output(
            p_base_sub,
            str(base["solver"]),
            basin_floor_applied=False,
            effective_floors=req_floors,
            hard_exceeded=False,
            soft_scale=1.0,
            base_passthrough=base,
        )

    base_satisfies_all = all(
        float(np.sum(w_base[active_basins_global[b_name]])) >= req_floors[b_name] - 1e-9
        for b_name in basin_order
    )
    if base_satisfies_all:
        return _build_output(
            p_base_sub,
            str(base["solver"]),
            basin_floor_applied=False,
            effective_floors=req_floors,
            hard_exceeded=False,
            soft_scale=1.0,
            base_passthrough=base,
        )

    # Step 3: Solve exact basin-floored LP at full requested per-basin floors
    M_AS = M[np.ix_(A, S)]
    active_groups_list = [active_basins_local[b_name] for b_name in basin_order]
    req_vec = [req_floors[b_name] for b_name in basin_order]
    p_req, v_req, solver_req = _solve_basin_floored_lp_once(M_AS, active_groups_list, req_vec)
    if p_req is None or v_req is None:
        raise ValueError(
            f"Infeasible basin floor constraints across {nb} active basins: {req_floors}"
        )

    # Step 4: Return full requested floors directly if within max_penalty_pp
    pen_req_pp = max(0.0, (v_req - v_base) * 100.0)
    if pen_req_pp <= cap_pp + 1e-9:
        return _build_output(
            p_req,
            solver_req,
            basin_floor_applied=True,
            effective_floors=req_floors,
            hard_exceeded=False,
            soft_scale=1.0,
        )

    # Step 5: Hard-basin protected penalty-cap scaling (soft basins only)
    if hard_set:
        floors_hard: Dict[str, float] = {
            b_name: (req_floors[b_name] if b_name in hard_set else 0.0) for b_name in basin_order
        }
        hard_satisfied_by_base = all(
            float(np.sum(w_base[active_basins_global[b_name]])) >= floors_hard[b_name] - 1e-9
            for b_name in basin_order
            if b_name in hard_set
        )
        if hard_satisfied_by_base:
            p_hard = p_base_sub
            v_hard = v_base
            solver_hard = str(base["solver"])
        else:
            hard_vec = [floors_hard[b_name] for b_name in basin_order]
            p_hard_opt, v_hard_opt, solver_hard = _solve_basin_floored_lp_once(
                M_AS, active_groups_list, hard_vec
            )
            if p_hard_opt is None or v_hard_opt is None:
                raise ValueError(
                    f"Infeasible hard basin floor constraints across active hard basins "
                    f"{active_hard_basins}: {floors_hard}"
                )
            p_hard = p_hard_opt
            v_hard = v_hard_opt

        pen_hard_pp = max(0.0, (v_hard - v_base) * 100.0)
        if pen_hard_pp > cap_pp + 1e-9:
            note = (
                f"Hard basins {active_hard_basins} alone incur +{pen_hard_pp:.4f} pp > "
                f"max_penalty_pp={cap_pp:.4f} pp; preserved hard floors verbatim and scaled soft basins to 0.0."
            )
            return _build_output(
                p_hard,
                solver_hard,
                basin_floor_applied=True,
                effective_floors=floors_hard,
                hard_exceeded=True,
                soft_scale=0.0,
                diagnostic_note=note,
            )

        if cap_pp <= 0.0:
            return _build_output(
                p_hard,
                solver_hard,
                basin_floor_applied=not hard_satisfied_by_base,
                effective_floors=floors_hard,
                hard_exceeded=False,
                soft_scale=0.0,
                base_passthrough=base if hard_satisfied_by_base else None,
            )

        lo = 0.0
        hi = 1.0
        best_alpha = 0.0
        best_p = p_hard
        best_solver = solver_hard
        for _ in range(20):
            mid = 0.5 * (lo + hi)
            mid_vec = [
                req_floors[b_name] if b_name in hard_set else mid * req_floors[b_name]
                for b_name in basin_order
            ]
            p_mid, v_mid, solver_mid = _solve_basin_floored_lp_once(M_AS, active_groups_list, mid_vec)
            if p_mid is not None and v_mid is not None and (v_mid - v_base) * 100.0 <= cap_pp:
                lo = mid
                best_alpha = mid
                best_p = p_mid
                best_solver = solver_mid
            else:
                hi = mid

        eff_floors = {
            b_name: (req_floors[b_name] if b_name in hard_set else best_alpha * req_floors[b_name])
            for b_name in basin_order
        }
        applied = bool((not hard_satisfied_by_base) or (best_alpha > 0.0))
        return _build_output(
            best_p,
            best_solver,
            basin_floor_applied=applied,
            effective_floors=eff_floors,
            hard_exceeded=False,
            soft_scale=best_alpha,
            base_passthrough=base if (not applied) else None,
        )

    # Step 6: No hard basins -> 20-step exact binary search on alpha in [0.0, 1.0] scaling all req_floors
    zero_floors = {b_name: 0.0 for b_name in basin_order}
    if cap_pp <= 0.0:
        return _build_output(
            p_base_sub,
            str(base["solver"]),
            basin_floor_applied=False,
            effective_floors=zero_floors,
            hard_exceeded=False,
            soft_scale=0.0,
            base_passthrough=base,
        )

    lo = 0.0
    hi = 1.0
    best_alpha = 0.0
    best_p = p_base_sub
    best_solver = str(base["solver"])
    for _ in range(20):
        mid = 0.5 * (lo + hi)
        mid_vec = [mid * req_floors[b_name] for b_name in basin_order]
        p_mid, v_mid, solver_mid = _solve_basin_floored_lp_once(M_AS, active_groups_list, mid_vec)
        if p_mid is not None and v_mid is not None and (v_mid - v_base) * 100.0 <= cap_pp:
            lo = mid
            best_alpha = mid
            best_p = p_mid
            best_solver = solver_mid
        else:
            hi = mid

    if best_alpha <= 0.0:
        return _build_output(
            p_base_sub,
            str(base["solver"]),
            basin_floor_applied=False,
            effective_floors=zero_floors,
            hard_exceeded=False,
            soft_scale=0.0,
            base_passthrough=base,
        )

    eff_floors = {b_name: best_alpha * req_floors[b_name] for b_name in basin_order}
    return _build_output(
        best_p,
        best_solver,
        basin_floor_applied=True,
        effective_floors=eff_floors,
        hard_exceeded=False,
        soft_scale=best_alpha,
    )


def _serialize_deploy_minimax(
    dm: Mapping[str, Any],
    names: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Converts a `solve_restricted_minimax_deploy` (or basin-floored) dict into a JSON-safe payload."""
    raw_w = dm.get("weights")
    if isinstance(raw_w, Mapping):
        weights_out: Any = {str(k_w): round(float(v_w), 8) for k_w, v_w in raw_w.items()}
    else:
        w_arr = np.asarray(raw_w, dtype=np.float64).reshape(-1)
        if "weights_by_name" in dm and isinstance(dm["weights_by_name"], Mapping):
            weights_out = {str(k_w): round(float(v_w), 8) for k_w, v_w in dm["weights_by_name"].items()}
        elif names is not None and len(names) == int(w_arr.shape[0]):
            weights_out = {str(lb): round(float(w), 8) for lb, w in zip(names, w_arr.tolist())}
        else:
            weights_out = [round(float(w), 8) for w in w_arr.tolist()]

    eligible_indices = [int(i) for i in dm.get("eligible_indices", [])]
    attacker_indices = [int(i) for i in dm.get("attacker_indices", [])]
    minimax_wr = float(dm.get("minimax_attacker_wr", 0.5))
    worst_idx = int(dm.get("worst_attacker_idx", 0))
    eff_sup = float(dm.get("eff_support", 0.0))

    out: Dict[str, Any] = {
        "solver": str(dm.get("solver", "simplex_lp")),
        "minimax_attacker_wr": round(minimax_wr, 6),
        "minimax_attacker_wr_pct": round(100.0 * minimax_wr, 4),
        "worst_attacker_idx": worst_idx,
        "eff_support": round(eff_sup, 6),
        "eligible_indices": eligible_indices,
        "attacker_indices": attacker_indices,
        "weights": weights_out,
    }

    if "worst_attacker_name" in dm:
        out["worst_attacker_name"] = str(dm["worst_attacker_name"])
    elif names is not None and 0 <= worst_idx < len(names):
        out["worst_attacker_name"] = str(names[worst_idx])

    if "eligible_names" in dm:
        out["eligible_names"] = [str(x) for x in dm["eligible_names"]]
    elif names is not None and all(0 <= i < len(names) for i in eligible_indices):
        out["eligible_names"] = [str(names[i]) for i in eligible_indices]

    if "attacker_names" in dm:
        out["attacker_names"] = [str(x) for x in dm["attacker_names"]]
    elif names is not None and all(0 <= i < len(names) for i in attacker_indices):
        out["attacker_names"] = [str(names[i]) for i in attacker_indices]

    if "attacker_weights_by_name" in dm and isinstance(dm["attacker_weights_by_name"], Mapping):
        out["attacker_weights"] = {
            str(k_q): round(float(v_q), 8) for k_q, v_q in dm["attacker_weights_by_name"].items()
        }
    elif "attacker_weights" in dm and dm["attacker_weights"] is not None:
        raw_q = dm["attacker_weights"]
        if isinstance(raw_q, Mapping):
            out["attacker_weights"] = {str(k_q): round(float(v_q), 8) for k_q, v_q in raw_q.items()}
        else:
            q_arr = np.asarray(raw_q, dtype=np.float64).reshape(-1)
            if names is not None and len(names) == int(q_arr.shape[0]):
                out["attacker_weights"] = {str(lb): round(float(q), 8) for lb, q in zip(names, q_arr.tolist())}
            else:
                out["attacker_weights"] = [round(float(q), 8) for q in q_arr.tolist()]
    if "dual_value" in dm and dm["dual_value"] is not None:
        out["dual_value"] = round(float(dm["dual_value"]), 6)

    if "attacker_wr_by_name" in dm and isinstance(dm["attacker_wr_by_name"], Mapping):
        out["attacker_wr_vs_deploy"] = {
            str(k_a): round(float(v_a), 6) for k_a, v_a in dm["attacker_wr_by_name"].items()
        }
    elif "attacker_wr_vs_deploy" in dm and isinstance(dm["attacker_wr_vs_deploy"], Mapping):
        out["attacker_wr_vs_deploy"] = {
            str(k_a): round(float(v_a), 6) for k_a, v_a in dm["attacker_wr_vs_deploy"].items()
        }
    elif "attacker_wrs" in dm:
        a_wrs = np.asarray(dm["attacker_wrs"], dtype=np.float64).reshape(-1)
        if names is not None and all(0 <= i < len(names) for i in attacker_indices) and len(attacker_indices) == a_wrs.shape[0]:
            out["attacker_wr_vs_deploy"] = {
                str(names[i]): round(float(wr), 6) for i, wr in zip(attacker_indices, a_wrs.tolist())
            }
        else:
            out["attacker_wr_vs_deploy"] = {
                str(i): round(float(wr), 6) for i, wr in zip(attacker_indices, a_wrs.tolist())
            }

    # Optional Targeted Orthogonal Basin-Floor metadata fields
    if "unconstrained_minimax_attacker_wr" in dm and dm["unconstrained_minimax_attacker_wr"] is not None:
        u_wr = float(dm["unconstrained_minimax_attacker_wr"])
        out["unconstrained_minimax_attacker_wr"] = round(u_wr, 6)
        out["unconstrained_minimax_attacker_wr_pct"] = round(100.0 * u_wr, 4)
    if "lp_penalty_pp" in dm and dm["lp_penalty_pp"] is not None:
        out["lp_penalty_pp"] = round(float(dm["lp_penalty_pp"]), 4)
    if "basin_floor_applied" in dm and dm["basin_floor_applied"] is not None:
        out["basin_floor_applied"] = bool(dm["basin_floor_applied"])
    if "requested_min_basin_weight" in dm and dm["requested_min_basin_weight"] is not None:
        out["requested_min_basin_weight"] = round(float(dm["requested_min_basin_weight"]), 6)
    if "effective_min_basin_weight" in dm and dm["effective_min_basin_weight"] is not None:
        out["effective_min_basin_weight"] = round(float(dm["effective_min_basin_weight"]), 6)
    if "requested_basin_floors" in dm and isinstance(dm["requested_basin_floors"], Mapping):
        out["requested_basin_floors"] = {
            str(k_b): round(float(v_b), 6) for k_b, v_b in dm["requested_basin_floors"].items()
        }
    if "effective_basin_floors" in dm and isinstance(dm["effective_basin_floors"], Mapping):
        out["effective_basin_floors"] = {
            str(k_b): round(float(v_b), 6) for k_b, v_b in dm["effective_basin_floors"].items()
        }
    if "hard_basins" in dm and dm["hard_basins"] is not None:
        out["hard_basins"] = [str(x) for x in dm["hard_basins"]]
    if "hard_basins_exceeded_cap" in dm and dm["hard_basins_exceeded_cap"] is not None:
        out["hard_basins_exceeded_cap"] = bool(dm["hard_basins_exceeded_cap"])
    if "effective_soft_scale" in dm and dm["effective_soft_scale"] is not None:
        out["effective_soft_scale"] = round(float(dm["effective_soft_scale"]), 6)
    if "diagnostic_note" in dm and dm["diagnostic_note"] is not None:
        out["diagnostic_note"] = str(dm["diagnostic_note"])
    if "max_penalty_pp" in dm and dm["max_penalty_pp"] is not None:
        out["max_penalty_pp"] = round(float(dm["max_penalty_pp"]), 4)
    if "basin_weights" in dm and isinstance(dm["basin_weights"], Mapping):
        out["basin_weights"] = {str(k_b): round(float(v_b), 8) for k_b, v_b in dm["basin_weights"].items()}
    if "active_basin_groups" in dm and isinstance(dm["active_basin_groups"], Mapping):
        out["active_basin_groups"] = {
            str(k_b): [int(i) for i in v_b] for k_b, v_b in dm["active_basin_groups"].items()
        }
    if "active_basin_names" in dm and isinstance(dm["active_basin_names"], Mapping):
        out["active_basin_names"] = {
            str(k_b): [str(x) for x in v_b] for k_b, v_b in dm["active_basin_names"].items()
        }
    elif (
        "active_basin_groups" in out
        and names is not None
        and all(0 <= i < len(names) for grp in out["active_basin_groups"].values() for i in grp)
    ):
        out["active_basin_names"] = {
            str(k_b): [str(names[i]) for i in v_b] for k_b, v_b in out["active_basin_groups"].items()
        }
    return out


# =============================================================================
# 2. Incremental Payoff Matrix Cache (`payoff_matrix.json`)
# =============================================================================


REQUIRED_CACHE_FIELDS: Tuple[str, ...] = (
    "w",
    "d",
    "l",
    "score",
    "ci_lo",
    "ci_hi",
    "avg_r",
    "r20_pct",
    "upg_farm_p1",
    "net_max_20",
)


class PayoffMatrixCache:
    """
    Incremental JSON cache for pairwise H2H evaluations keyed by:
      `(row_sha256, col_sha256, sim_hash, mask_version, games, seed_start, seed_end)`

    Automatically skips already-evaluated pairs and invalidates cleanly whenever
    `sim_hash`, `mask_version`, checkpoint SHA-256, game count, or seed range changes.
    """

    SCHEMA_VERSION = "nash-psro-cache-v1"

    def __init__(self, path: Union[str, Path]) -> None:
        self.path = Path(path)
        self.entries: Dict[str, Dict[str, Any]] = {}
        if self.path.exists():
            self.load()

    @staticmethod
    def make_key(
        row_sha256: str,
        col_sha256: str,
        sim_hash: str,
        mask_version: str,
        games: int,
        seed_start: int,
        seed_end: int,
    ) -> str:
        parts = (
            str(row_sha256).strip(),
            str(col_sha256).strip(),
            str(sim_hash).strip(),
            str(mask_version).strip(),
            str(int(games)),
            str(int(seed_start)),
            str(int(seed_end)),
        )
        return "|".join(parts)

    def load(self) -> None:
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Corrupt PayoffMatrixCache at {self.path}: expected JSON object")
        entries = raw.get("entries")
        if not isinstance(entries, dict):
            raise ValueError(f"Corrupt PayoffMatrixCache at {self.path}: missing 'entries' dict")
        self.entries = dict(entries)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": self.SCHEMA_VERSION,
            "updated_utc": _utc_now(),
            "count": len(self.entries),
            "entries": self.entries,
        }
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, self.path)

    def get(
        self,
        row_sha256: str,
        col_sha256: str,
        sim_hash: str,
        mask_version: str,
        games: int,
        seed_start: int,
        seed_end: int,
    ) -> Optional[Dict[str, Any]]:
        key = self.make_key(row_sha256, col_sha256, sim_hash, mask_version, games, seed_start, seed_end)
        return self.entries.get(key)

    def has(
        self,
        row_sha256: str,
        col_sha256: str,
        sim_hash: str,
        mask_version: str,
        games: int,
        seed_start: int,
        seed_end: int,
    ) -> bool:
        return self.get(row_sha256, col_sha256, sim_hash, mask_version, games, seed_start, seed_end) is not None

    def put(
        self,
        row_sha256: str,
        col_sha256: str,
        sim_hash: str,
        mask_version: str,
        games: int,
        seed_start: int,
        seed_end: int,
        record: Mapping[str, Any],
        *,
        auto_save: bool = False,
    ) -> str:
        rec = dict(record)
        w = int(rec.get("w", 0))
        d = int(rec.get("d", 0))
        l = int(rec.get("l", 0))
        n = max(w + d + l, int(games))
        if "score" not in rec or "ci_lo" not in rec or "ci_hi" not in rec:
            p, lo, hi = wilson_ci(w + 0.5 * d, max(w + d + l, 1))
            rec.setdefault("score", round(p, 6))
            rec.setdefault("ci_lo", round(lo, 6))
            rec.setdefault("ci_hi", round(hi, 6))
        rec["w"] = w
        rec["d"] = d
        rec["l"] = l
        rec["score"] = float(rec["score"])
        rec["ci_lo"] = float(rec["ci_lo"])
        rec["ci_hi"] = float(rec["ci_hi"])
        rec["avg_r"] = float(rec.get("avg_r", 0.0))
        rec["r20_pct"] = float(rec.get("r20_pct", 0.0))
        rec["upg_farm_p1"] = float(rec.get("upg_farm_p1", 0.0))
        rec["net_max_20"] = float(rec.get("net_max_20", 0.0))
        if rec.get("seed_scores") is not None:
            rec["seed_scores"] = [round(float(x), 6) for x in rec["seed_scores"]]
        for sk_fld in ("a_as_p0_wr_pct", "a_as_p1_wr_pct", "seat_skew_pp", "seat_skew_z"):
            if rec.get(sk_fld) is not None:
                rec[sk_fld] = float(rec[sk_fld])
        rec["sim_hash"] = str(sim_hash)
        rec["mask_version"] = str(mask_version)
        rec["games"] = int(games)
        rec["completed"] = int(w + d + l) if (w + d + l) > 0 else int(n)
        rec["seed_start"] = int(seed_start)
        rec["seed_end"] = int(seed_end)
        rec["row_sha256"] = str(row_sha256)
        rec["col_sha256"] = str(col_sha256)
        rec["updated_utc"] = _utc_now()

        for fld in REQUIRED_CACHE_FIELDS:
            if fld not in rec:
                raise ValueError(f"Missing required cache field: {fld}")

        key = self.make_key(row_sha256, col_sha256, sim_hash, mask_version, games, seed_start, seed_end)
        self.entries[key] = rec
        if auto_save:
            self.save()
        return key

    def put_symmetric_pair(
        self,
        row_sha256: str,
        col_sha256: str,
        sim_hash: str,
        mask_version: str,
        games: int,
        seed_start: int,
        seed_end: int,
        record_ab: Mapping[str, Any],
        record_ba: Optional[Mapping[str, Any]] = None,
        *,
        auto_save: bool = False,
    ) -> Tuple[str, str]:
        k_ab = self.put(
            row_sha256, col_sha256, sim_hash, mask_version, games, seed_start, seed_end, record_ab, auto_save=False
        )
        if record_ba is None:
            w = int(record_ab.get("l", 0))
            d = int(record_ab.get("d", 0))
            l = int(record_ab.get("w", 0))
            p_ba, lo_w, hi_w = wilson_ci(w + 0.5 * d, max(w + d + l, 1))
            sc = (1.0 - float(record_ab["score"])) if "score" in record_ab else p_ba
            lo = (1.0 - float(record_ab["ci_hi"])) if "ci_hi" in record_ab else lo_w
            hi = (1.0 - float(record_ab["ci_lo"])) if "ci_lo" in record_ab else hi_w
            ba: Dict[str, Any] = {
                "w": w,
                "d": d,
                "l": l,
                "score": round(max(0.0, min(1.0, sc)), 6),
                "ci_lo": round(max(0.0, min(1.0, lo)), 6),
                "ci_hi": round(max(0.0, min(1.0, hi)), 6),
                "avg_r": float(record_ab.get("avg_r", 0.0)),
                "r20_pct": float(record_ab.get("r20_pct", 0.0)),
                "upg_farm_p1": float(record_ab.get("opp_upg_farm_p1", record_ab.get("upg_farm_p1", 0.0))),
                "net_max_20": float(record_ab.get("opp_net_max_20", record_ab.get("net_max_20", 0.0))),
            }
            if "seed_scores" in record_ab and record_ab["seed_scores"] is not None:
                ba["seed_scores"] = [round(1.0 - float(x), 6) for x in record_ab["seed_scores"]]
            if record_ab.get("a_as_p0_wr_pct") is not None and record_ab.get("a_as_p1_wr_pct") is not None:
                b_p0 = round(100.0 - float(record_ab["a_as_p1_wr_pct"]), 3)
                b_p1 = round(100.0 - float(record_ab["a_as_p0_wr_pct"]), 3)
                ba["a_as_p0_wr_pct"] = b_p0
                ba["a_as_p1_wr_pct"] = b_p1
                ba["seat_skew_pp"] = round(b_p0 - b_p1, 3)
            elif record_ab.get("seat_skew_pp") is not None:
                ba["seat_skew_pp"] = float(record_ab["seat_skew_pp"])
            if record_ab.get("seat_skew_z") is not None:
                ba["seat_skew_z"] = float(record_ab["seat_skew_z"])
        else:
            ba = dict(record_ba)
        k_ba = self.put(
            col_sha256, row_sha256, sim_hash, mask_version, games, seed_start, seed_end, ba, auto_save=False
        )
        if auto_save:
            self.save()
        return k_ab, k_ba

    def build_cells_map(
        self,
        member_shas: Sequence[str],
        sim_hash: str,
        mask_version: str,
        games: int,
        seed_start: int,
        seed_end: int,
    ) -> Dict[Tuple[int, int], Dict[str, Any]]:
        """Returns exact per-cell metadata dict keyed by `(i, j)` (`i != j`) for `export_v5_payoff_json`."""
        k = len(member_shas)
        cells: Dict[Tuple[int, int], Dict[str, Any]] = {}
        for i in range(k):
            for j in range(k):
                if i == j:
                    continue
                rec = self.get(member_shas[i], member_shas[j], sim_hash, mask_version, games, seed_start, seed_end)
                if rec is not None:
                    cells[(i, j)] = dict(rec)
        return cells

    def missing_pairs(
        self,
        member_shas: Sequence[str],
        sim_hash: str,
        mask_version: str,
        games: int,
        seed_start: int,
        seed_end: int,
    ) -> List[Tuple[int, int]]:
        """Returns upper-triangular `(i, j)` pairs (`i < j`) missing either `(i, j)` or `(j, i)` in cache."""
        k = len(member_shas)
        missing: List[Tuple[int, int]] = []
        for i in range(k):
            for j in range(i + 1, k):
                has_ij = self.has(member_shas[i], member_shas[j], sim_hash, mask_version, games, seed_start, seed_end)
                has_ji = self.has(member_shas[j], member_shas[i], sim_hash, mask_version, games, seed_start, seed_end)
                if not (has_ij and has_ji):
                    missing.append((i, j))
        return missing

    def build_matrix(
        self,
        member_shas: Sequence[str],
        sim_hash: str,
        mask_version: str,
        games: int,
        seed_start: int,
        seed_end: int,
    ) -> Tuple[np.ndarray, Dict[Tuple[int, int], Tuple[int, int, int]], Dict[Tuple[int, int], np.ndarray]]:
        """
        Assembles `(M, pair_wdl, pair_seed_scores)` from cached entries for `member_shas`.
        Raises `KeyError` if any off-diagonal pair is missing.
        """
        k = len(member_shas)
        M = np.full((k, k), 0.5, dtype=np.float64)
        pair_wdl: Dict[Tuple[int, int], Tuple[int, int, int]] = {}
        pair_seeds: Dict[Tuple[int, int], np.ndarray] = {}
        for i in range(k):
            for j in range(i + 1, k):
                rec_ij = self.get(member_shas[i], member_shas[j], sim_hash, mask_version, games, seed_start, seed_end)
                rec_ji = self.get(member_shas[j], member_shas[i], sim_hash, mask_version, games, seed_start, seed_end)
                if rec_ij is None or rec_ji is None:
                    raise KeyError(f"Missing cached payoff pair ({i}, {j}) for sim_hash={sim_hash}")
                s_ij = 0.5 * (float(rec_ij["score"]) + (1.0 - float(rec_ji["score"])))
                M[i, j] = s_ij
                M[j, i] = 1.0 - s_ij
                pair_wdl[(i, j)] = (int(rec_ij["w"]), int(rec_ij["d"]), int(rec_ij["l"]))
                if rec_ij.get("seed_scores") is not None:
                    pair_seeds[(i, j)] = np.asarray(rec_ij["seed_scores"], dtype=np.float64)
        return M, pair_wdl, pair_seeds

    def invalidate_mismatched_sim_hash(self, valid_sim_hash: str, *, auto_save: bool = False) -> int:
        """Removes all cached entries whose `sim_hash != valid_sim_hash`."""
        drop = [k for k, v in self.entries.items() if str(v.get("sim_hash", "")) != str(valid_sim_hash)]
        for k in drop:
            del self.entries[k]
        if auto_save and drop:
            self.save()
        return len(drop)

    def migrate_mask_version(
        self,
        old_mask_version: str,
        new_mask_version: str,
        *,
        auto_save: bool = False,
    ) -> int:
        """
        Migrates cached entries matching `old_mask_version` in place to `new_mask_version`,
        rebuilding canonical keys without losing any H2H cells.
        Returns the number of migrated directed entries.
        """
        old_mv = str(old_mask_version).strip()
        new_mv = str(new_mask_version).strip()
        if old_mv == new_mv:
            return 0
        new_entries: Dict[str, Dict[str, Any]] = {}
        migrated = 0
        for key, rec in self.entries.items():
            rec_mv = str(rec.get("mask_version", "")).strip()
            parts = key.split("|")
            if rec_mv == old_mv or (len(parts) == 7 and parts[3] == old_mv):
                updated = dict(rec)
                updated["mask_version"] = new_mv
                new_key = self.make_key(
                    str(updated.get("row_sha256", parts[0])),
                    str(updated.get("col_sha256", parts[1])),
                    str(updated.get("sim_hash", parts[2])),
                    new_mv,
                    int(updated.get("games", int(parts[4]))),
                    int(updated.get("seed_start", int(parts[5]))),
                    int(updated.get("seed_end", int(parts[6]))),
                )
                new_entries[new_key] = updated
                migrated += 1
            else:
                new_entries[key] = rec
        self.entries = new_entries
        if auto_save and migrated > 0:
            self.save()
        return migrated


# =============================================================================
# 3. V5 Payoff JSON Exporter (`train_v5.py --pfsp-mode nash --payoff-json`)
# =============================================================================


def export_v5_payoff_json(
    out_path: Union[str, Path],
    names: Sequence[str],
    nash_weights: Sequence[float],
    payoff_matrix: Any,
    meta: Optional[Mapping[str, Any]] = None,
    *,
    meta_solver: str = "nash",
    qre_tau: Optional[float] = None,
    exact_nash_lp: Optional[Mapping[str, Any]] = None,
    neural_only_qre: Optional[Mapping[str, Any]] = None,
    deploy_minimax: Optional[Mapping[str, Any]] = None,
    deploy_minimax_basin_floored: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Exports a payoff JSON file 100% schema-compatible with:
      `rl/train_v5.py --pfsp-mode nash --payoff-json <out_path>`

    Key compatibility guarantees:
      - `checkpoints[i]["meta"]["label"] == names[i]` (and `"path"` populated if given in `meta["paths"]`)
        so `train_v5.py` resolves every league checkpoint stem without unmatched-name errors.
      - `h2h["matrix"][row][col]["wr_pct"]` contains exact percentage scores in `[0, 100]`.
      - `h2h["nash"]["weights"]` contains exact Nash probabilities keyed by `names[i]`.
    """
    M = _validate_and_symmetrize_payoff(payoff_matrix)
    k = M.shape[0]
    labels = [str(nm) for nm in names]
    w_arr = np.asarray(nash_weights, dtype=np.float64)
    if len(labels) != k or w_arr.shape != (k,):
        raise ValueError(f"Dimension mismatch: names={len(labels)}, weights={w_arr.shape}, matrix={M.shape}")
    if len(set(labels)) != len(labels):
        raise ValueError(f"Duplicate strategy names in export_v5_payoff_json: {labels}")
    w_arr = np.clip(w_arr, 0.0, None)
    w_sum = float(w_arr.sum())
    if w_sum <= 0.0:
        raise ValueError("nash_weights must have positive sum")
    w_arr = w_arr / w_sum

    meta_dict = dict(meta or {})
    paths_map: Mapping[str, str] = meta_dict.get("paths") or {}
    cell_meta: Mapping[Tuple[int, int], Mapping[str, Any]] = meta_dict.get("cells") or {}
    games_per_pair = int(meta_dict.get("games_per_pair", 400))

    ev = M @ w_arr
    expl = max(0.0, float(np.max(ev) - 0.5))
    gv_zero_sum = float(2.0 * np.min(w_arr @ M) - 1.0)

    checkpoints_list: List[Dict[str, Any]] = []
    for lb in labels:
        p_str = str(paths_map.get(lb, f"{lb}.pt"))
        checkpoints_list.append(
            {
                "meta": {
                    "label": lb,
                    "path": p_str,
                }
            }
        )

    matrix_dict: Dict[str, Dict[str, Any]] = {lb: {} for lb in labels}
    pairs_list: List[Dict[str, Any]] = []
    abs_skews: List[float] = []
    signed_skews: List[float] = []
    for i in range(k):
        for j in range(k):
            if i == j:
                continue
            sc = float(M[i, j])
            cm = (
                cell_meta.get((i, j))
                or cell_meta.get((labels[i], labels[j]))
                or cell_meta.get(f"{labels[i]}|{labels[j]}")
                or {}
            )
            if ("w" in cm and "l" in cm) or ("a_wins" in cm and "b_wins" in cm):
                aw = int(cm["w"] if "w" in cm else cm["a_wins"])
                dr = int(cm.get("d", cm.get("draws", 0)))
                bw = int(cm["l"] if "l" in cm else cm["b_wins"])
                comp = int(aw + dr + bw) if (aw + dr + bw) > 0 else int(cm.get("completed", games_per_pair))
            else:
                comp = int(cm.get("completed", 0) or games_per_pair)
                aw = int(round(sc * comp))
                dr = 0
                bw = max(0, comp - aw)
            _, lo_w, hi_w = wilson_ci(aw + 0.5 * dr, max(comp, 1))
            if "ci_lo" in cm and cm["ci_lo"] is not None:
                ci_lo_pct = round(100.0 * float(cm["ci_lo"]), 4)
            elif "ci_lo_pct" in cm and cm["ci_lo_pct"] is not None:
                ci_lo_pct = round(float(cm["ci_lo_pct"]), 4)
            else:
                ci_lo_pct = round(100.0 * lo_w, 4)
            if "ci_hi" in cm and cm["ci_hi"] is not None:
                ci_hi_pct = round(100.0 * float(cm["ci_hi"]), 4)
            elif "ci_hi_pct" in cm and cm["ci_hi_pct"] is not None:
                ci_hi_pct = round(float(cm["ci_hi_pct"]), 4)
            else:
                ci_hi_pct = round(100.0 * hi_w, 4)
            avg_round_val = float(cm.get("avg_r", cm.get("avg_round", 0.0)))
            r20_val = float(cm.get("r20_pct", 0.0))
            cell: Dict[str, Any] = {
                "completed": comp,
                "a_wins": aw,
                "draws": dr,
                "b_wins": bw,
                "wr_pct": round(100.0 * sc, 6),
                "ci_lo_pct": ci_lo_pct,
                "ci_hi_pct": ci_hi_pct,
                "avg_round": round(avg_round_val, 3),
                "r20_pct": round(r20_val, 3),
            }
            for sk_k, digits in (
                ("a_as_p0_wr_pct", 3),
                ("a_as_p1_wr_pct", 3),
                ("seat_skew_pp", 3),
                ("seat_skew_z", 3),
            ):
                if cm.get(sk_k) is not None:
                    cell[sk_k] = round(float(cm[sk_k]), digits)
            matrix_dict[labels[i]][labels[j]] = cell
            if i < j:
                pairs_list.append({"a": labels[i], "b": labels[j], **cell})
                if cell.get("seat_skew_pp") is not None and math.isfinite(float(cell["seat_skew_pp"])):
                    sk_v = float(cell["seat_skew_pp"])
                    abs_skews.append(abs(sk_v))
                    signed_skews.append(sk_v)

    seat_skew_summary: Dict[str, Any] = {
        "max_abs_pp": round(max(abs_skews), 4) if abs_skews else 0.0,
        "mean_abs_pp": round(float(np.mean(abs_skews)), 4) if abs_skews else 0.0,
        "mean_signed_pp": round(float(np.mean(signed_skews)), 4) if signed_skews else 0.0,
        "n_pairs": len(abs_skews),
    }

    eff_support = float(1.0 / np.sum(np.square(w_arr, dtype=np.float64))) if k > 0 else 0.0
    nash_block: Dict[str, Any] = {
        "solver": str(meta_dict.get("solver", "nash_psro")),
        "game_value": round(gv_zero_sum, 6),
        "max_exploitability": round(2.0 * expl, 6),
        "exploitability_wr_units": round(expl, 6),
        "eff_support": round(eff_support, 6),
        "weights": {lb: round(float(w), 8) for lb, w in zip(labels, w_arr.tolist())},
        "expected_wr_vs_nash_pct": {
            lb: round(100.0 * float(e), 4) for lb, e in zip(labels, ev.tolist())
        },
    }
    if "bootstrap_ci" in meta_dict and meta_dict["bootstrap_ci"] is not None:
        nash_block["bootstrap_ci"] = meta_dict["bootstrap_ci"]

    meta_out: Dict[str, Any] = {k_m: v_m for k_m, v_m in meta_dict.items() if k_m not in ("cells",)}
    ms_norm = str(meta_solver).strip().lower()
    if ms_norm == "qre" or exact_nash_lp is not None:
        meta_out["meta_solver"] = ms_norm
        if qre_tau is not None:
            meta_out["qre_tau"] = float(qre_tau)
        if exact_nash_lp is not None:
            meta_out["exact_nash_lp"] = dict(exact_nash_lp)
        elif "exact_nash_lp" not in meta_out:
            meta_out["exact_nash_lp"] = solve_symmetric_nash(M, n_boot=0).to_dict(labels)
    if neural_only_qre is not None:
        meta_out["neural_only_qre"] = dict(neural_only_qre)
    if deploy_minimax is not None:
        meta_out["deploy_minimax"] = _serialize_deploy_minimax(deploy_minimax, labels)
    if deploy_minimax_basin_floored is not None:
        meta_out["deploy_minimax_basin_floored"] = _serialize_deploy_minimax(
            deploy_minimax_basin_floored, labels
        )
    elif isinstance(meta_out.get("deploy_minimax_basin_floored"), Mapping):
        meta_out["deploy_minimax_basin_floored"] = _serialize_deploy_minimax(
            meta_out["deploy_minimax_basin_floored"], labels
        )

    payload: Dict[str, Any] = {
        "timestamp_utc": _utc_now(),
        "schema": "v5_nash_payoff_v1",
        "env": {
            "sim_hash": str(meta_dict.get("sim_hash", "")),
            "mask_version": str(meta_dict.get("mask_version", "")),
        },
        "meta": meta_out,
        "checkpoints": checkpoints_list,
        "h2h": {
            "games_per_pair": games_per_pair,
            "matrix": matrix_dict,
            "pairs": pairs_list,
            "seat_skew": seat_skew_summary,
            "nash": nash_block,
        },
    }

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_p.with_suffix(out_p.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, out_p)
    return payload


# =============================================================================
# 4. Population Pruning, Mixture Exploitability & Exploiter Hygiene
# =============================================================================


def prune_population(
    entries: Sequence[Mapping[str, Any]],
    nash_weights: Union[Sequence[float], Mapping[str, float]],
    max_size: int = 12,
    min_nash: float = 0.01,
    *,
    payoff_matrix: Optional[Any] = None,
    unpin_dead_anchors: bool = False,
    dead_anchor_max_nash: float = 0.001,
    dead_anchor_max_wr_vs_latest: float = 0.35,
    deploy_minimax_weights: Optional[Mapping[str, float]] = None,
    min_deploy_weight: float = 0.01,
    min_mains: int = 6,
    max_exploiters: Optional[int] = 6,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Prunes a PSRO population down to `max_size` while strictly preserving:
      1. Every strategy with `deploy_minimax_weights.get(name, 0.0) >= min_deploy_weight`
         (NEVER evicts active `deploy_minimax` co-defenders!)
      2. Every strategy with `nash_weight >= min_nash` (subject to `max_exploiters` cap so
         exploiters can NEVER crowd out vetted `role == "main"` defenders!)
      3. Every fixed bot anchor (`dfa_ref` / `is_fixed_bot_member`) permanently, and every
         anchor benchmark (`entry.get("is_anchor", False)` or `entry.get("role") == "anchor"`)
         UNLESS `unpin_dead_anchors=True` AND it is a non-`dfa_ref` Gen-0 anchor with
         `nash_weight < dead_anchor_max_nash`, not in `deploy_minimax` support, AND
         `mean_wr_vs_latest_gen < dead_anchor_max_wr_vs_latest`
      4. Every entry from the latest generation (`entry.get("generation") == max_gen`,
         subject to `max_exploiters` only if latest gen itself exceeds the cap)
      5. At least `min(min_mains, max_size // 2)` vetted `role == "main"` defenders (whenever
         enough mains exist), demoting non-latest/non-deploy-support exploiters first if needed.

    If the union of hard-protected strategies already exceeds `max_size`, all hard-protected
    strategies are retained (safety invariant: Nash/deploy support & pinned anchors are never dropped).
    Returns `(kept_entries, pruned_entries)` preserving original relative order.
    """
    n = len(entries)
    if n == 0:
        return [], []

    items = [dict(e) for e in entries]
    if isinstance(nash_weights, Mapping):
        w_list = [float(nash_weights.get(str(e.get("name", "")), 0.0)) for e in items]
    else:
        w_list = [float(x) for x in nash_weights]
        if len(w_list) != n:
            raise ValueError(f"nash_weights length {len(w_list)} != entries length {n}")

    if deploy_minimax_weights is not None:
        dm_w_list = [float(deploy_minimax_weights.get(str(e.get("name", "")), 0.0)) for e in items]
    else:
        dm_w_list = [0.0] * n

    gens = [int(e.get("generation", 0)) for e in items]
    max_gen = max(gens)
    latest_indices = [j for j, g_j in enumerate(gens) if g_j == max_gen]

    M_arr: Optional[np.ndarray] = None
    if payoff_matrix is not None:
        M_cand = np.asarray(payoff_matrix, dtype=np.float64)
        if M_cand.shape == (n, n):
            M_arr = M_cand

    mean_wr_vs_latest: Dict[int, Optional[float]] = {}
    for i, e in enumerate(items):
        if max_gen > 0 and M_arr is not None:
            opp_latest = [j for j in latest_indices if j != i]
            mean_wr_vs_latest[i] = float(np.mean([M_arr[i, j] for j in opp_latest])) if opp_latest else None
        elif "mean_wr_vs_latest_gen" in e and e["mean_wr_vs_latest_gen"] is not None:
            mean_wr_vs_latest[i] = float(e["mean_wr_vs_latest_gen"])
        else:
            mean_wr_vs_latest[i] = None

    is_fixed_bot_arr: List[bool] = []
    is_anchor_arr: List[bool] = []
    is_exploiter_arr: List[bool] = []
    is_main_arr: List[bool] = []
    is_latest_arr: List[bool] = []
    in_deploy_arr: List[bool] = []
    in_nash_arr: List[bool] = []

    for i, (e, w, dmw) in enumerate(zip(items, w_list, dm_w_list)):
        role_l = str(e.get("role", "")).strip().lower()
        fb = is_fixed_bot_member(e) or str(e.get("name", "")).strip().lower() == DFA_REF_MEMBER_NAME
        is_fixed_bot_arr.append(fb)
        is_anchor_arr.append(bool(e.get("is_anchor", False)) or role_l == "anchor")
        is_exploiter_arr.append((not fb) and role_l.startswith("exploiter"))
        is_main_arr.append((not fb) and role_l == "main")
        is_latest_arr.append(gens[i] == max_gen)
        in_deploy_arr.append(float(dmw) >= float(min_deploy_weight))
        in_nash_arr.append(float(w) >= float(min_nash))

    def _rank_key(idx: int) -> Tuple[float, float, int, float, float, int]:
        return (
            dm_w_list[idx],
            w_list[idx],
            gens[idx],
            float(mean_wr_vs_latest[idx]) if mean_wr_vs_latest[idx] is not None else float(items[idx].get("ev_vs_nash", 0.5)),
            float(items[idx].get("ev_vs_nash", 0.5)),
            idx,
        )

    # Enforce hard exploiter cap so exploiters can never crowd out vetted `role == "main"` defenders
    capped_out_exploiters: set[int] = set()
    if max_exploiters is not None:
        eff_max_exp = max(0, int(max_exploiters))
        all_exp = [i for i in range(n) if is_exploiter_arr[i]]
        if len(all_exp) > eff_max_exp:
            all_exp.sort(
                key=lambda idx: (
                    1 if in_deploy_arr[idx] else 0,
                    1 if is_latest_arr[idx] else 0,
                    *_rank_key(idx),
                ),
                reverse=True,
            )
            capped_out_exploiters = set(all_exp[eff_max_exp:])

    protected_idx: set[int] = set()
    for i in range(n):
        if i in capped_out_exploiters:
            continue
        is_dead_gen0_anchor = False
        if (
            unpin_dead_anchors
            and is_anchor_arr[i]
            and (not is_fixed_bot_arr[i])
            and (not in_deploy_arr[i])
            and gens[i] == 0
            and max_gen > 0
            and float(w_list[i]) < float(dead_anchor_max_nash)
        ):
            wr_lat = mean_wr_vs_latest.get(i)
            if wr_lat is not None and wr_lat < float(dead_anchor_max_wr_vs_latest):
                is_dead_gen0_anchor = True

        if (
            is_fixed_bot_arr[i]
            or in_deploy_arr[i]
            or is_latest_arr[i]
            or in_nash_arr[i]
            or (is_anchor_arr[i] and not is_dead_gen0_anchor)
        ):
            protected_idx.add(i)

    # Enforce vetted main defender floor (scaled cleanly to max_size so small max_size tests stay compatible)
    eff_min_mains = min(max(0, int(min_mains)), max(0, int(max_size) // 2))
    prot_mains = [i for i in protected_idx if is_main_arr[i]]
    if len(prot_mains) < eff_min_mains:
        rem_mains = [i for i in range(n) if is_main_arr[i] and i not in protected_idx]
        rem_mains.sort(key=_rank_key, reverse=True)
        need_mains = rem_mains[: max(0, eff_min_mains - len(prot_mains))]
        if need_mains:
            overflow = (len(protected_idx) + len(need_mains)) - int(max_size)
            if overflow > 0:
                demotable_exp = [
                    i
                    for i in protected_idx
                    if is_exploiter_arr[i] and (not is_latest_arr[i]) and (not in_deploy_arr[i])
                ]
                demotable_exp.sort(key=_rank_key)  # weakest exploiters demoted first
                for exp_i in demotable_exp[:overflow]:
                    protected_idx.remove(exp_i)
            budget = max(0, int(max_size) - len(protected_idx))
            for m_i in need_mains[:budget]:
                protected_idx.add(m_i)

    eligible = [i for i in range(n) if i not in capped_out_exploiters]
    if len(eligible) <= max_size:
        keep_set = set(eligible)
    elif len(protected_idx) >= max_size:
        keep_set = set(protected_idx)
    else:
        # Rank expendable candidates by (deploy_minimax_w DESC, nash_weight DESC, generation DESC, mean_wr_vs_latest DESC, ev_vs_nash DESC, index DESC)
        expendable = [i for i in eligible if i not in protected_idx]
        expendable.sort(key=_rank_key, reverse=True)
        slots_left = max(0, int(max_size) - len(protected_idx))
        keep_set = set(protected_idx) | set(expendable[:slots_left])

    kept = [items[i] for i in range(n) if i in keep_set]
    pruned = [items[i] for i in range(n) if i not in keep_set]
    return kept, pruned


def evaluate_exploiter_vs_nash_mixture(
    per_member_scores: Union[Mapping[str, float], Sequence[float]],
    nash_weights: Union[Mapping[str, float], Sequence[float]],
    seed_scores_by_member: Optional[Union[Mapping[str, Sequence[float]], Sequence[Sequence[float]]]] = None,
    *,
    member_wdl: Optional[Union[Mapping[str, Any], Sequence[Tuple[int, int, int]]]] = None,
    fallback_games_per_member: int = 400,
    n_boot: int = 5000,
    fallback_n_boot: int = 10000,
    seed: int = 0,
    gate_threshold: float = 0.75,
    stretch_threshold: float = 0.65,
    admit_threshold: float = 0.55,
    support_eps: float = 0.01,
) -> Dict[str, Any]:
    """
    Computes exact population Nash-mixture exploitability:
      `mixture_score = sum_i p_i * score(exploiter, M_i)`
    alongside paired-by-seed bootstrap 95% CI (or 10,000-resample multinomial `(w, d, l)`
    bootstrap fallback when `seed_scores_by_member` is absent/empty so `ci_lo` / `ci_hi`
    are NEVER `None`), worst-member WR, and gate/admission flags.
    """
    if isinstance(per_member_scores, Mapping):
        names = list(per_member_scores.keys())
        scores = np.array([float(per_member_scores[nm]) for nm in names], dtype=np.float64)
        if isinstance(nash_weights, Mapping):
            missing = [nm for nm in names if nm not in nash_weights]
            if missing:
                raise KeyError(f"Missing Nash weights for members: {missing}")
            w_raw = np.array([float(nash_weights[nm]) for nm in names], dtype=np.float64)
        else:
            w_raw = np.asarray(nash_weights, dtype=np.float64)
    else:
        scores = np.asarray(per_member_scores, dtype=np.float64)
        names = [f"m{i}" for i in range(scores.shape[0])]
        w_raw = np.asarray(nash_weights, dtype=np.float64)

    k = scores.shape[0]
    if k == 0 or w_raw.shape != (k,):
        raise ValueError(f"Invalid shapes: scores={scores.shape}, nash_weights={w_raw.shape}")
    w_raw = np.clip(w_raw, 0.0, None)
    w_sum = float(w_raw.sum())
    if w_sum <= 0.0:
        raise ValueError("nash_weights must sum to > 0")
    p = w_raw / w_sum

    mixture_score = float(np.dot(p, scores))
    worst_idx = int(np.argmax(scores))
    best_def_idx = int(np.argmin(scores))
    support_mask = p >= float(support_eps)
    if np.any(support_mask):
        sup_indices = np.flatnonzero(support_mask)
        worst_sup_idx = int(sup_indices[int(np.argmax(scores[sup_indices]))])
    else:
        worst_sup_idx = worst_idx

    ci_lo: Optional[float] = None
    ci_hi: Optional[float] = None
    per_member_ci: Dict[str, List[float]] = {}
    n_seeds_paired = 0
    eff_n_boot = 0
    ci_method = "paired_seed_bootstrap"

    has_seed_scores = seed_scores_by_member is not None and len(seed_scores_by_member) > 0
    if has_seed_scores:
        seed_arrays: List[np.ndarray] = []
        if isinstance(seed_scores_by_member, Mapping):
            for nm in names:
                if nm not in seed_scores_by_member:
                    raise KeyError(f"Missing seed_scores_by_member for '{nm}'")
                seed_arrays.append(np.asarray(seed_scores_by_member[nm], dtype=np.float64))
        else:
            if len(seed_scores_by_member) != k:
                raise ValueError(f"seed_scores_by_member len {len(seed_scores_by_member)} != {k}")
            seed_arrays = [np.asarray(a, dtype=np.float64) for a in seed_scores_by_member]

        lengths = {int(a.size) for a in seed_arrays}
        if len(lengths) != 1 or next(iter(lengths)) <= 0:
            raise ValueError(f"All members must have equal non-empty seed score arrays for paired bootstrap, got lengths {lengths}")
        n_seeds_paired = next(iter(lengths))
        eff_n_boot = max(1, int(n_boot))
        # Shape: (K, S)
        S_mat = np.stack(seed_arrays, axis=0)
        # Paired per-seed mixture score vector of length S: m_s = sum_i p_i * S_mat[i, s]
        paired_mix = p @ S_mat  # (S,)
        rng = np.random.default_rng(int(seed))
        idx_b = rng.integers(0, n_seeds_paired, size=(eff_n_boot, n_seeds_paired))
        boot_mix = paired_mix[idx_b].mean(axis=1)
        ci_lo = float(np.percentile(boot_mix, 2.5))
        ci_hi = float(np.percentile(boot_mix, 97.5))
        for i, nm in enumerate(names):
            b_m = S_mat[i][idx_b].mean(axis=1)
            per_member_ci[nm] = [round(float(np.percentile(b_m, 2.5)), 6), round(float(np.percentile(b_m, 97.5)), 6)]
    else:
        # Multinomial (w, d, l) 10,000-resample bootstrap fallback so scorecard.json NEVER emits null CIs
        ci_method = "multinomial_wdl_bootstrap"
        eff_n_boot = max(int(fallback_n_boot), int(n_boot), 10000)
        rng = np.random.default_rng(int(seed))
        boot_mix = np.zeros((eff_n_boot,), dtype=np.float64)
        fb_n = max(1, int(fallback_games_per_member))
        for i, nm in enumerate(names):
            wdl_t: Optional[Tuple[int, int, int]] = None
            if member_wdl is not None:
                raw_entry = None
                if isinstance(member_wdl, Mapping):
                    raw_entry = member_wdl.get(nm)
                elif i < len(member_wdl):
                    raw_entry = member_wdl[i]
                if isinstance(raw_entry, Mapping):
                    wdl_t = (
                        int(raw_entry.get("w", raw_entry.get("a_wins", 0))),
                        int(raw_entry.get("d", raw_entry.get("draws", 0))),
                        int(raw_entry.get("l", raw_entry.get("b_wins", 0))),
                    )
                elif raw_entry is not None and len(raw_entry) == 3:
                    wdl_t = (int(raw_entry[0]), int(raw_entry[1]), int(raw_entry[2]))

            if wdl_t is not None and (wdl_t[0] + wdl_t[1] + wdl_t[2]) > 0:
                w_c, d_c, l_c = max(0, wdl_t[0]), max(0, wdl_t[1]), max(0, wdl_t[2])
                n_tot = w_c + d_c + l_c
                probs = np.array([w_c / n_tot, d_c / n_tot, l_c / n_tot], dtype=np.float64)
                probs /= probs.sum()
                draws = rng.multinomial(n_tot, probs, size=eff_n_boot)
                b_m = (draws[:, 0] + 0.5 * draws[:, 1]) / float(n_tot)
            else:
                p_i = max(0.0, min(1.0, float(scores[i])))
                probs = np.array([p_i, 0.0, 1.0 - p_i], dtype=np.float64)
                draws = rng.multinomial(fb_n, probs, size=eff_n_boot)
                b_m = draws[:, 0] / float(fb_n)

            boot_mix += float(p[i]) * b_m
            per_member_ci[nm] = [round(float(np.percentile(b_m, 2.5)), 6), round(float(np.percentile(b_m, 97.5)), 6)]
        ci_lo = float(np.percentile(boot_mix, 2.5))
        ci_hi = float(np.percentile(boot_mix, 97.5))

    return {
        "mixture_score": round(mixture_score, 6),
        "mixture_wr_pct": round(100.0 * mixture_score, 3),
        "ci_lo": round(ci_lo, 6),
        "ci_hi": round(ci_hi, 6),
        "ci_lo_pct": round(100.0 * ci_lo, 3),
        "ci_hi_pct": round(100.0 * ci_hi, 3),
        "ci_method": ci_method,
        "n_seeds_paired": int(n_seeds_paired),
        "n_boot": int(eff_n_boot),
        "worst_member": names[worst_idx],
        "worst_member_score": round(float(scores[worst_idx]), 6),
        "worst_member_wr_pct": round(100.0 * float(scores[worst_idx]), 3),
        "worst_support_member": names[worst_sup_idx],
        "worst_support_wr_pct": round(100.0 * float(scores[worst_sup_idx]), 3),
        "best_defended_member": names[best_def_idx],
        "best_defended_wr_pct": round(100.0 * float(scores[best_def_idx]), 3),
        "per_member": {
            nm: {
                "score": round(float(sc), 6),
                "wr_pct": round(100.0 * float(sc), 3),
                "nash_weight": round(float(wi), 6),
                "ci95": per_member_ci.get(nm),
            }
            for nm, sc, wi in zip(names, scores.tolist(), p.tolist())
        },
        "passes_gate": bool(mixture_score <= float(gate_threshold)),
        "passes_stretch": bool(mixture_score <= float(stretch_threshold)),
        "should_admit": bool(mixture_score > float(admit_threshold)),
        "thresholds": {
            "gate": float(gate_threshold),
            "stretch": float(stretch_threshold),
            "admit": float(admit_threshold),
        },
    }


def _parse_train_log_points(source: Union[str, Path, Sequence[Mapping[str, Any]]]) -> List[Dict[str, Any]]:
    """
    Normalizes exploiter training metrics from:
      - a sequence of dicts (`upd`/`update`, `wr_pct`/`win`, `avg_r`/`avg_round`/`avgR`, optional `ep`)
      - a `.jsonl` metrics file (`train_metrics.jsonl`)
      - a `.log` stdout file from `train_spatial.py` or `train_v5.py`
    """
    if not isinstance(source, (str, Path)):
        pts: List[Dict[str, Any]] = []
        for row in source:
            upd = int(row.get("upd", row.get("update", 0)))
            wr = float(row.get("wr_pct", row.get("win", 0.0)))
            avgr = float(row.get("avg_r", row.get("avg_round", row.get("avgR", 0.0))))
            ep = int(row.get("ep", row.get("ep_window", 100)))
            pts.append({"upd": upd, "wr_pct": wr, "avg_r": avgr, "ep": ep})
        pts.sort(key=lambda r: r["upd"])
        return pts

    p = Path(source)
    if not p.exists():
        return []
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    pts = []
    if p.suffix.lower() == ".jsonl":
        for ln in lines:
            ln = ln.strip()
            if not ln:
                continue
            row = json.loads(ln)
            wr_raw = row.get("wr_pct", row.get("win", row.get("wr", 0.0)))
            pts.append(
                {
                    "upd": int(row.get("update", row.get("upd", 0))),
                    "wr_pct": float(wr_raw),
                    "avg_r": float(row.get("avg_round", row.get("avg_r", row.get("avgR", 0.0)))),
                    "ep": int(row.get("ep_window", row.get("ep", 100))),
                }
            )
        pts.sort(key=lambda r: r["upd"])
        return pts

    # Match both train_spatial.py and train_v5.py stdout log lines
    pat_v4 = re.compile(r"upd=\s*(\d+)\s*\|.*?ep=\s*(\d+)\s+WR=\s*([0-9.]+)%\s+avgR=\s*([0-9.]+)")
    # Real train_v5.py format: `[U   10/250] WR= 17.6% (n=500) R=10.6 | ...`
    pat_v5_real = re.compile(
        r"\[U\s*(\d+)\s*/\s*\d+\]\s+WR=\s*([0-9.]+)%\s*\(n=\s*(\d+)\)\s+R=\s*([0-9.]+)"
    )
    # Legacy V5 format: `U 10 | ... WR=17.6% avgR=10.6`
    pat_v5_legacy = re.compile(r"U\s*(\d+)\s*\|.*?WR=\s*([0-9.]+)%\s+avgR=\s*([0-9.]+)")
    for ln in lines:
        m4 = pat_v4.search(ln)
        if m4:
            pts.append(
                {
                    "upd": int(m4.group(1)),
                    "ep": int(m4.group(2)),
                    "wr_pct": float(m4.group(3)),
                    "avg_r": float(m4.group(4)),
                }
            )
            continue
        m5r = pat_v5_real.search(ln)
        if m5r:
            pts.append(
                {
                    "upd": int(m5r.group(1)),
                    "ep": int(m5r.group(3)),
                    "wr_pct": float(m5r.group(2)),
                    "avg_r": float(m5r.group(4)),
                }
            )
            continue
        m5 = pat_v5_legacy.search(ln)
        if m5:
            pts.append(
                {
                    "upd": int(m5.group(1)),
                    "ep": 100,
                    "wr_pct": float(m5.group(2)),
                    "avg_r": float(m5.group(3)),
                }
            )
    pts.sort(key=lambda r: r["upd"])
    return pts


def check_exploiter_hygiene(
    train_log_metrics: Union[str, Path, Sequence[Mapping[str, Any]]],
    *,
    u100_min_wr: float = 5.0,
    min_avg_r: float = 10.0,
    sharp_climb_window: int = 50,
    sharp_climb_delta_pp: float = 15.0,
    target_wr_pct: float = 90.0,
    min_ep_for_valid: int = 10,
    skip_warmup_updates: int = 15,
) -> Dict[str, Any]:
    """
    Enforces R7 Exploiter Hygiene checks on a training curve / log:
      1. `< 5%` WR at U100 discard flag (`u100_discard`)
      2. `avgR < 10` degenerate-round flag (`low_avg_r_flag`)
      3. Sharp-climb extension check over the last 50 updates (`sharp_climb_extend`)
      4. Exact `upd_to_90%` (first update and 2-consecutive sustained update) extraction,
         ignoring critic-warmup updates `upd <= skip_warmup_updates` (falling back to all
         points if every logged point is `<= skip_warmup_updates`).
    """
    raw_pts = _parse_train_log_points(train_log_metrics)
    pts = [p for p in raw_pts if int(p.get("ep", 100)) >= int(min_ep_for_valid)]
    if not pts:
        return {
            "num_points": 0,
            "u100_wr_pct": None,
            "u100_discard": False,
            "low_avg_r_flag": False,
            "final_avg_r": 0.0,
            "sharp_climb_extend": False,
            "last_window_delta_pp": 0.0,
            "upd_to_90_pct": None,
            "sustained2_upd_to_90_pct": None,
            "peak_wr_pct": 0.0,
            "peak_wr_upd": None,
            "final_wr_pct": 0.0,
            "tail5_mean_wr_pct": 0.0,
            "final_upd": None,
            "healthy": False,
            "flags": ["empty_log"],
        }

    # 1. Exact upd_to_90% & peak WR (ignoring critic-warmup updates upd <= skip_warmup_updates)
    post_warmup_pts = [pt for pt in pts if int(pt["upd"]) > int(skip_warmup_updates)]
    metric_pts = post_warmup_pts if post_warmup_pts else pts
    upd_to_90: Optional[int] = None
    sustained2_to_90: Optional[int] = None
    consec_90 = 0
    peak_wr = -1.0
    peak_upd: Optional[int] = None
    for pt in metric_pts:
        wr = float(pt["wr_pct"])
        u = int(pt["upd"])
        if wr > peak_wr:
            peak_wr = wr
            peak_upd = u
        if wr >= float(target_wr_pct):
            if upd_to_90 is None:
                upd_to_90 = u
            consec_90 += 1
            if consec_90 >= 2 and sustained2_to_90 is None:
                sustained2_to_90 = u
        else:
            consec_90 = 0

    # 2. U100 check (< 5% WR at U100 -> discard)
    u100_candidates = [pt for pt in pts if 80 <= int(pt["upd"]) <= 110]
    u100_pt: Optional[Dict[str, Any]] = None
    if u100_candidates:
        u100_pt = min(u100_candidates, key=lambda pt: (abs(int(pt["upd"]) - 100), int(pt["upd"])))
    else:
        le_100 = [pt for pt in pts if int(pt["upd"]) <= 100]
        if le_100 and int(pts[-1]["upd"]) >= 100:
            u100_pt = le_100[-1]
    u100_wr = float(u100_pt["wr_pct"]) if u100_pt is not None else None
    u100_discard = bool(u100_wr is not None and u100_wr < float(u100_min_wr))

    # 3. avgR < 10 flag (checked on final window median & final point)
    tail_pts = pts[-min(5, len(pts)) :]
    tail_avg_r = float(np.median([float(pt["avg_r"]) for pt in tail_pts]))
    tail_mean_wr = float(np.mean([float(pt["wr_pct"]) for pt in tail_pts]))
    final_avg_r = float(pts[-1]["avg_r"])
    low_avg_r_flag = bool(tail_avg_r < float(min_avg_r) or final_avg_r < float(min_avg_r))

    # 4. Sharp climb in last 50 updates (still actively climbing before saturation -> extend!)
    final_upd = int(pts[-1]["upd"])
    final_wr = float(pts[-1]["wr_pct"])
    target_ref_upd = final_upd - int(sharp_climb_window)
    ref_candidates = [pt for pt in pts if int(pt["upd"]) <= target_ref_upd]
    if ref_candidates:
        ref_pt = ref_candidates[-1]
    else:
        ref_pt = pts[0]
    last_delta_pp = final_wr - float(ref_pt["wr_pct"])
    span_u = final_upd - int(ref_pt["upd"])
    sharp_climb_extend = bool(
        span_u >= max(10, int(sharp_climb_window) // 2)
        and last_delta_pp >= float(sharp_climb_delta_pp)
        and final_wr < float(target_wr_pct)
    )

    flags: List[str] = []
    if u100_discard:
        flags.append(f"discard_u100_wr_lt_{u100_min_wr:g}pct")
    if low_avg_r_flag:
        flags.append(f"low_avg_r_lt_{min_avg_r:g}")
    if sharp_climb_extend:
        flags.append(f"extend_sharp_climb_+{last_delta_pp:.1f}pp")

    return {
        "num_points": len(pts),
        "u100_wr_pct": round(u100_wr, 3) if u100_wr is not None else None,
        "u100_upd": int(u100_pt["upd"]) if u100_pt is not None else None,
        "u100_discard": u100_discard,
        "low_avg_r_flag": low_avg_r_flag,
        "final_avg_r": round(final_avg_r, 3),
        "tail_median_avg_r": round(tail_avg_r, 3),
        "sharp_climb_extend": sharp_climb_extend,
        "last_window_delta_pp": round(last_delta_pp, 3),
        "last_window_span_updates": int(span_u),
        "upd_to_90_pct": upd_to_90,
        "sustained2_upd_to_90_pct": sustained2_to_90,
        "peak_wr_pct": round(peak_wr, 3),
        "peak_wr_upd": peak_upd,
        "final_wr_pct": round(final_wr, 3),
        "tail5_mean_wr_pct": round(tail_mean_wr, 3),
        "final_upd": final_upd,
        "healthy": bool((not u100_discard) and (not low_avg_r_flag)),
        "flags": flags,
    }
