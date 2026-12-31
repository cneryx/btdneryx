"""
Step 1B — High-Precision V5 Policy Scoreboard & Cross-Architecture H2H Payoff Matrix.

Evaluates V5 checkpoints (`oracle_ptr` and `resunet_micro`) across the canonical 10-bot gauntlet
with exact Wilson 95% CIs, sim provenance (`sim_hash`, `spatial_arch`), V5 Semi-MDP & micro telemetry
(`Farm%`, `MaxFarms`, `Avg R`, `R18+%`, `R25+%`, `Wait(1/4/12)%`, `Reserve`, `SetTarget*`, `SetAce*`,
`Darts`, `Aces`, `Sends`, `Boosts`), and mirror-balanced `--h2h` payoff matrices — including seamless
head-to-head matches between an `oracle_ptr` checkpoint and a `resunet_micro` checkpoint simultaneously!

Usage:
  .venv/Scripts/python.exe scripts/eval_v5_scoreboard.py --ckpts a.pt b.pt --games 400 --h2h --sim2real --out-md out.md --out-json out.json
"""

from __future__ import annotations

import argparse
import datetime as _dt
import inspect
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl.cand_map_summary import build_cand_map_summary


def _call_act_v5_batch_with_map_summaries(
    act_v5_batch_fn: Any,
    map_summaries: Any = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Passes `map_summaries` to `act_v5_batch` whenever the function accepts it."""
    if "map_summaries" in inspect.signature(act_v5_batch_fn).parameters:
        kwargs["map_summaries"] = map_summaries
    return act_v5_batch_fn(**kwargs)


DEFAULT_BOT_POOL: List[str] = [
    "Grandmaster",
    "GreedyBot",
    "ProFarm",
    "FarmAllOut",
    "NFM",
    "HFI",
    "NFI",
    "TFW",
    "CBM",
    "NIV",
]

BOT_MODE_REGISTRY: Dict[str, Tuple[str, int]] = {
    "grandmaster": ("Grandmaster", 21),
    "gm": ("Grandmaster", 21),
    "greedybot": ("GreedyBot", 19),
    "greedy": ("GreedyBot", 19),
    "profarm": ("ProFarm", 5),
    "farmallout": ("FarmAllOut", 17),
    "fao": ("FarmAllOut", 17),
    "nfm": ("NFM", 9),
    "hfi": ("HFI", 12),
    "nfi": ("NFI", 6),
    "tfw": ("TFW", 7),
    "cbm": ("CBM", 11),
    "niv": ("NIV", 14),
    "macro": ("Macro", 1),
    "agro": ("Agro", 2),
    "bfw": ("BFW", 8),
    "bfs": ("BFS", 13),
    "hiv": ("HIV", 15),
    "dfaref": ("DfaReferenceBot", 26),
    "dfa_ref": ("DfaReferenceBot", 26),
    "dfareferencebot": ("DfaReferenceBot", 26),
}

# Exact tower footprint radii matching data/towers.toml (Dart, Farm, Ace)
_TOWER_FOOTPRINT_RADII = (8.0, 28.0, 18.0)

VALID_STRATEGY_Z = ("uncond", "rush", "farm", "macro", "zero")


def parse_ckpt_z_spec(raw: str, default_z: str = "") -> Tuple[Path, str]:
    """
    Parses checkpoint spec supporting optional `:z` suffix (e.g. `main.pt:farm`,
    `C:\\dir\\main.pt:rush`) without splitting on Windows drive colons.
    """
    s = raw.strip()
    z_role = default_z.strip().lower()
    if ":" in s:
        head, tail = s.rsplit(":", 1)
        if tail.strip().lower() in VALID_STRATEGY_Z and head:
            s = head
            z_role = tail.strip().lower()
    return Path(s), z_role


def _simplex_min_lp(c: np.ndarray, A_eq: np.ndarray, b_eq: np.ndarray, max_pivots: int = 10000) -> Optional[np.ndarray]:
    """
    Exact Two-Phase Simplex solver for:
      min c^T x  subject to  A_eq x = b_eq, x >= 0  (b_eq >= 0)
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
            # Bland's rule: smallest index with strictly negative reduced cost
            neg = np.flatnonzero(rc < -eps)
            if neg.size == 0:
                return True
            enter = int(neg[0])
            col = tab[:-1, enter]
            pos = np.flatnonzero(col > eps)
            if pos.size == 0:
                return False  # unbounded
            ratios = tab[pos, -1] / col[pos]
            min_r = float(np.min(ratios))
            ties = pos[np.abs(ratios - min_r) <= 1e-12]
            leave = int(min(ties, key=lambda r: basis[r]))
            _pivot(tab, basis, leave, enter)
        return False

    # Phase I: artificial variables a_0..a_{m-1}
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
        return None  # infeasible

    # Drive any remaining degenerate artificial variables out of the basis
    for i in range(m):
        if basis[i] >= n:
            nz = np.flatnonzero(np.abs(tab1[i, :n]) > 1e-10)
            if nz.size > 0:
                _pivot(tab1, basis, i, int(nz[0]))

    # Phase II: optimize original objective c^T x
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


def solve_zero_sum_nash(payoff_matrix: np.ndarray) -> Tuple[np.ndarray, float, float, str]:
    """
    Solves the exact maximin Nash equilibrium for a 2-player zero-sum game with payoff matrix `A`
    (`A[i, j]` = expected payoff of row player `i` vs col player `j`, e.g. `(WR - 50) / 50`).

    Returns `(weights, game_value, max_exploitability, solver_name)`:
      - `weights`: `(M,)` probability simplex vector maximizing `min_j (weights^T A)_j`
      - `game_value`: `min_j (weights^T A)_j`
      - `max_exploitability`: `max_j (-weights^T A)_j` (for symmetric zero-sum games, 0.0 at exact Nash)
      - `solver_name`: `"scipy_highs"`, `"simplex_lp"`, or `"regret_matching_plus"`
    """
    A = np.asarray(payoff_matrix, dtype=np.float64)
    M = A.shape[0]
    if M == 0:
        return np.empty((0,), dtype=np.float64), 0.0, 0.0, "trivial"
    if M == 1:
        return np.ones((1,), dtype=np.float64), float(A[0, 0]), 0.0, "trivial"

    # Shift matrix so every entry is strictly positive (guarantees optimal LP value u* > 0)
    shift = max(1.0, float(-np.min(A)) + 1.0)
    B = A + shift  # B > 0

    def _eval_sol(p: np.ndarray) -> Tuple[np.ndarray, float, float]:
        p = np.clip(p, 0.0, None)
        s = float(p.sum())
        p = (p / s) if s > 0.0 else np.full((M,), 1.0 / M, dtype=np.float64)
        payoffs = p @ A
        g_val = float(np.min(payoffs))
        # Exploitability of p against best-response column opponent (for symmetric zero-sum: -g_val)
        expl = max(0.0, float(np.max(-payoffs)))
        return p, g_val, expl

    # 1. Try scipy.optimize.linprog (HiGHS) if installed
    try:
        from scipy.optimize import linprog  # type: ignore

        res = linprog(
            c=np.ones((M,), dtype=np.float64),
            A_ub=-B.T,
            b_ub=-np.ones((M,), dtype=np.float64),
            bounds=(0.0, None),
            method="highs",
        )
        if res.success and res.x is not None and float(np.sum(res.x)) > 1e-12:
            p, gv, expl = _eval_sol(res.x)
            return p, gv, expl, "scipy_highs"
    except Exception:
        pass

    # 2. Exact Two-Phase Simplex LP in pure NumPy:
    #    min 1^T y  s.t.  B^T y - s = 1,  y >= 0, s >= 0
    c_lp = np.concatenate((np.ones((M,), dtype=np.float64), np.zeros((M,), dtype=np.float64)))
    A_eq = np.concatenate((B.T, -np.eye(M, dtype=np.float64)), axis=1)
    b_eq = np.ones((M,), dtype=np.float64)
    sol = _simplex_min_lp(c_lp, A_eq, b_eq)
    if sol is not None:
        y = sol[:M]
        if float(y.sum()) > 1e-12:
            p, gv, expl = _eval_sol(y)
            # Check exact LP optimality (for antisymmetric A, gv == 0 and expl < 1e-6)
            if expl < 1e-5 or np.max(np.abs(A + A.T)) > 1e-6:
                return p, gv, expl, "simplex_lp"

    # 3. Safety net: Regret Matching+ (guaranteed convergence on any degenerate matrix)
    reg = np.zeros((M,), dtype=np.float64)
    avg = np.zeros((M,), dtype=np.float64)
    p_cur = np.full((M,), 1.0 / M, dtype=np.float64)
    for it in range(1, 20001):
        u_vec = A @ p_cur
        u_cur = float(p_cur @ u_vec)
        reg = np.maximum(0.0, reg + (u_vec - u_cur))
        rs = float(reg.sum())
        p_cur = (reg / rs) if rs > 1e-12 else np.full((M,), 1.0 / M, dtype=np.float64)
        avg += float(it) * p_cur
    p, gv, expl = _eval_sol(avg)
    return p, gv, expl, "regret_matching_plus"


def wilson_ci(successes: float, n: int, z: float = 1.959963984540054) -> Tuple[float, float, float]:
    if n <= 0:
        return 0.0, 0.0, 1.0
    p = max(0.0, min(1.0, float(successes) / float(n)))
    z2 = z * z
    nf = float(n)
    denom = 1.0 + z2 / nf
    center = (p + z2 / (2.0 * nf)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * nf)) / nf)) / denom
    return p, max(0.0, center - margin), min(1.0, center + margin)


def two_proportion_z(k1: float, n1: int, k2: float, n2: int) -> float:
    """Two-proportion z-statistic comparing k1/n1 vs k2/n2."""
    if n1 <= 0 or n2 <= 0:
        return 0.0
    p1 = float(k1) / float(n1)
    p2 = float(k2) / float(n2)
    p_pool = (float(k1) + float(k2)) / float(n1 + n2)
    se = math.sqrt(max(p_pool * (1.0 - p_pool) * (1.0 / float(n1) + 1.0 / float(n2)), 0.0))
    return (p1 - p2) / se if se > 1e-12 else 0.0


def bootstrap_nash_ci(
    matrix: Dict[str, Dict[str, Any]],
    labels: Sequence[str],
    n_boot: int = 1000,
    seed: int = 0,
) -> Dict[str, Any]:
    """
    Parametric multinomial bootstrap 95% confidence intervals over Nash equilibrium weights
    and game value from a pairwise H2H matrix.
    """
    M = len(labels)
    if M == 0:
        return {"n_boot": int(n_boot), "seed": int(seed), "weights_ci95": {}, "game_value_ci95": [0.0, 0.0]}
    if M == 1:
        return {
            "n_boot": int(n_boot),
            "seed": int(seed),
            "weights_ci95": {labels[0]: [1.0, 1.0]},
            "game_value_ci95": [0.0, 0.0],
        }

    rng = np.random.default_rng(int(seed))
    pair_samples: Dict[Tuple[int, int], np.ndarray] = {}
    for i in range(M):
        for j in range(i + 1, M):
            cell = matrix.get(labels[i], {}).get(labels[j], {})
            comp = int(cell.get("completed", 0))
            if comp > 0 and "a_wins" in cell and "b_wins" in cell:
                aw = max(0, int(cell.get("a_wins", 0)))
                dr = max(0, int(cell.get("draws", 0)))
                bw = max(0, int(cell.get("b_wins", 0)))
                tot = max(aw + dr + bw, 1)
                probs = np.array([aw / tot, dr / tot, bw / tot], dtype=np.float64)
                probs /= probs.sum()
                draws_m = rng.multinomial(comp, probs, size=int(n_boot))
                wr_b = (draws_m[:, 0] + 0.5 * draws_m[:, 1]) / float(comp)
                pair_samples[(i, j)] = 2.0 * wr_b - 1.0
            else:
                wr = float(cell.get("wr_pct", 50.0)) / 100.0
                pair_samples[(i, j)] = np.full((int(n_boot),), 2.0 * wr - 1.0, dtype=np.float64)

    w_boot = np.zeros((int(n_boot), M), dtype=np.float64)
    gv_boot = np.zeros((int(n_boot),), dtype=np.float64)
    A_b = np.zeros((M, M), dtype=np.float64)
    for b in range(int(n_boot)):
        A_b.fill(0.0)
        for (i, j), arr in pair_samples.items():
            v = float(arr[b])
            A_b[i, j] = v
            A_b[j, i] = -v
        w_sol, gv_sol, _, _ = solve_zero_sum_nash(A_b)
        w_boot[b] = w_sol
        gv_boot[b] = gv_sol

    weights_ci95: Dict[str, List[float]] = {}
    for i, lb in enumerate(labels):
        lo, hi = np.percentile(w_boot[:, i], [2.5, 97.5])
        weights_ci95[lb] = [round(float(lo), 6), round(float(hi), 6)]
    gv_lo, gv_hi = np.percentile(gv_boot, [2.5, 97.5])
    return {
        "n_boot": int(n_boot),
        "seed": int(seed),
        "weights_ci95": weights_ci95,
        "game_value_ci95": [round(float(gv_lo), 6), round(float(gv_hi), 6)],
    }


def resolve_bots(bots_arg: str) -> List[Tuple[str, int]]:
    out: List[Tuple[str, int]] = []
    seen = set()
    for raw in bots_arg.split(","):
        key = raw.strip().lower()
        if not key:
            continue
        if key not in BOT_MODE_REGISTRY:
            valid = ", ".join(DEFAULT_BOT_POOL)
            raise ValueError(f"Unknown bot '{raw.strip()}'. Valid defaults: {valid}")
        label, mode = BOT_MODE_REGISTRY[key]
        if label not in seen:
            seen.add(label)
            out.append((label, mode))
    if not out:
        raise ValueError("Bot list is empty.")
    return out


def _extract_ckpt_meta(path: Path, ckpt: dict, model: Any, strategy_z: str = "") -> Dict[str, Any]:
    import btdb_env
    tag = ckpt.get("tag") or ckpt.get("run_name") or ckpt.get("spatial_arch", "v5")
    eff_z = str(strategy_z).strip().lower()
    if not eff_z:
        ck_z = str(ckpt.get("strategy_z", "")).strip().lower()
        if ck_z == "mix":
            eff_z = "uncond"
        elif ck_z in VALID_STRATEGY_Z:
            eff_z = ck_z
    base_label = path.stem
    label = f"{base_label}:{strategy_z}" if strategy_z else base_label
    return {
        "path": str(path),
        "label": label,
        "strategy_z": eff_z,
        "forbid_farm": bool(ckpt.get("forbid_farm", False)),
        "forbid_subbrf_farm_p2": bool(ckpt.get("forbid_subbrf_farm_p2", False)),
        "disable_reserve": bool(ckpt.get("disable_reserve", False)),
        "wait1_only": bool(ckpt.get("wait1_only", False)),
        "has_ep_locked_feature": bool(getattr(model, "has_ep_locked_feature", ckpt.get("has_ep_locked_feature", False))),
        "update": int(ckpt.get("update", -1)),
        "tag": str(tag),
        "arch": str(ckpt.get("arch", "v5_dfa_gru")),
        "spatial_arch": str(getattr(model, "spatial_arch", ckpt.get("spatial_arch", "oracle_ptr"))),
        "tower_encoder_mode": str(getattr(model, "tower_encoder_mode", ckpt.get("tower_encoder_mode", "flat"))),
        "decoupled_ptr_query": bool(getattr(model, "decoupled_ptr_query", ckpt.get("decoupled_ptr_query", False))),
        "legal_target_cond": bool(getattr(model, "legal_target_cond", ckpt.get("legal_target_cond", False))),
        "obs_dim": int(getattr(model, "obs_dim", ckpt.get("obs_dim", int(btdb_env.V5_OBS_DIM)))),
        "num_types": int(getattr(model, "num_types", ckpt.get("num_types", 51))),
        "z_dim": int(getattr(model, "z_dim", ckpt.get("z_dim", 4))),
        "hidden": int(getattr(model, "hidden", ckpt.get("hidden", 512))),
        "gru_dim": int(getattr(model, "gru_dim", ckpt.get("gru_dim", 384))),
        "ptr_dim": int(getattr(model, "ptr_dim", ckpt.get("ptr_dim", 64))),
        "ckpt_sim_hash": str(ckpt.get("sim_hash", "")),
    }


def _dedupe_labels(metas: List[Dict[str, Any]]) -> None:
    counts: Dict[str, int] = {}
    for m in metas:
        counts[m["label"]] = counts.get(m["label"], 0) + 1
    for m in metas:
        if counts[m["label"]] > 1:
            p = Path(m["path"])
            z_suf = f":{m['strategy_z']}" if m.get("strategy_z") else ""
            m["label"] = f"{p.parent.name}/{p.stem}{z_suf}"


def _load_v5_for_eval(
    path: Path,
    device: Any,
    amp_dtype: Any,
    strategy_z: str = "",
    expected_sim_hash: str = "",
    allow_hash_mismatch: bool = False,
) -> Tuple[Any, Dict[str, Any]]:
    import btdb_env
    from rl.train_v5 import load_v5_model

    model, ckpt = load_v5_model(
        str(path),
        device,
        expected_sim_hash=expected_sim_hash,
        allow_hash_mismatch=allow_hash_mismatch,
    )
    exp_obs = int(btdb_env.V5_OBS_DIM)
    has_ep_lk = bool(getattr(model, "has_ep_locked_feature", False))
    allowed_obs = {exp_obs, exp_obs + 1} if has_ep_lk else {exp_obs}
    if model.obs_dim not in allowed_obs:
        raise RuntimeError(
            f"Checkpoint {path} has obs_dim={model.obs_dim}, expected V5_OBS_DIM={exp_obs}"
            + (f" (or {exp_obs + 1} with has_ep_locked_feature=True)." if has_ep_lk else ".")
        )
    model = model.to(device=device, dtype=amp_dtype).eval()
    if device.type == "cuda":
        model.gru.flatten_parameters()
        model.critic_gru.flatten_parameters()
    meta = _extract_ckpt_meta(path, ckpt, model, strategy_z=strategy_z)
    return model, meta


def _compute_live_oracle_bits_from_obs(
    obs_gpu: Any,                # (B, 1030)
    map_ids_gpu: Any,            # (B,) int64
    cand_feats_gpu: Any,         # (M, 3, 128, 15)
    cand_xy_gpu: Any,            # (M, 3, 128, 2) f32
    coarse_bits_i64: Any,        # (B, 3, 19) int64
    bit_masks_64: Any,           # (64,) int64
) -> Tuple[Any, Any]:
    """
    Computes exact live `(B, 3, 2)` int64 oracle candidate bitmasks on GPU for mixed
    `oracle_ptr` vs `resunet_micro` H2H (where the underlying env runs in `resunet_micro` mode).
    Intersects static candidate validity, exact live tower-footprint separation, AND coarse cell
    legality so every legal oracle candidate cleanly maps to a legal `(coarse, micro)` placement!
    """
    import torch
    from rl.train_v5 import (
        MAP_H_PX, MAP_W_PX, NUM_TOWER_SLOTS, OWN_TOWERS_END, OWN_TOWERS_START,
        SPATIAL_H, SPATIAL_W, TOWER_FEAT_DIM, unpack_u64_bits_1200,
    )

    B = obs_gpu.shape[0]
    dev = obs_gpu.device
    c_valid = cand_feats_gpu[map_ids_gpu, :, :, 0] > 0.5         # (B, 3, 128)
    c_xy = cand_xy_gpu[map_ids_gpu].float()                      # (B, 3, 128, 2)

    # Check live tower overlap against exact footprint radii
    towers = obs_gpu[:, OWN_TOWERS_START:OWN_TOWERS_END].reshape(B, NUM_TOWER_SLOTS, TOWER_FEAT_DIM).float()
    present = towers[..., 0] > 0.5                               # (B, 24)
    t_kinds = towers[..., 1:4]                                   # (B, 24, 3)
    radii = torch.tensor(_TOWER_FOOTPRINT_RADII, dtype=torch.float32, device=dev)
    t_rad = (t_kinds * radii.view(1, 1, 3)).sum(dim=-1)          # (B, 24)
    t_xy = torch.stack((towers[..., 4] * MAP_W_PX, towers[..., 5] * MAP_H_PX), dim=-1)  # (B, 24, 2)

    # (B, 3, 128, 1, 2) - (B, 1, 1, 24, 2) -> (B, 3, 128, 24)
    diff = c_xy.unsqueeze(3) - t_xy.view(B, 1, 1, NUM_TOWER_SLOTS, 2)
    dist2 = (diff * diff).sum(dim=-1)
    min_d = radii.view(1, 3, 1, 1) + t_rad.view(B, 1, 1, NUM_TOWER_SLOTS)
    overlap = present.view(B, 1, 1, NUM_TOWER_SLOTS) & (dist2 < min_d * min_d)
    free_overlap = ~overlap.any(dim=-1)                          # (B, 3, 128)

    # Intersect with live coarse mask so (x, y) -> (coarse, micro) is guaranteed legal
    cx = (c_xy[..., 0] / 16.0).floor().clamp(0, SPATIAL_W - 1).long()
    cy = (c_xy[..., 1] / 16.0).floor().clamp(0, SPATIAL_H - 1).long()
    c_cell = cy * SPATIAL_W + cx                                 # (B, 3, 128)
    coarse_bool = unpack_u64_bits_1200(coarse_bits_i64, bit_masks_64)  # (B, 3, 1200)
    cell_legal = coarse_bool.gather(2, c_cell)                   # (B, 3, 128)

    live_mask = c_valid & free_overlap & cell_legal              # (B, 3, 128) bool
    # Pack (B, 3, 128) bool -> (B, 3, 2) int64
    lm2 = live_mask.view(B, 3, 2, 64)
    packed = (lm2.to(torch.int64) * bit_masks_64.view(1, 1, 1, 64)).sum(dim=-1)
    has_any = live_mask.any(dim=-1)                              # (B, 3) bool
    return packed, has_any


def _oracle_actions_to_resunet_coords(
    at_np: np.ndarray,
    arg1_np: np.ndarray,
    arg2_np: np.ndarray,
    mids_np: np.ndarray,
    cand_xy_np: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Converts `oracle_ptr` placement actions `(at in 3..5, arg1=cand_idx)` to `(coarse, micro)`."""
    a1_out = arg1_np.copy()
    a2_out = arg2_np.copy()
    pl = np.flatnonzero((at_np >= 3) & (at_np <= 5))
    if pl.size > 0:
        slots = at_np[pl] - 3
        mids = mids_np[pl]
        cidx = np.clip(arg1_np[pl], 0, cand_xy_np.shape[2] - 1)
        xy = cand_xy_np[mids, slots, cidx]                       # (K, 2)
        cx = np.clip(np.floor(xy[:, 0] / 16.0).astype(np.int64), 0, 29)
        cy = np.clip(np.floor(xy[:, 1] / 16.0).astype(np.int64), 0, 39)
        mx = np.clip(np.floor((xy[:, 0] - cx * 16.0) / 4.0).astype(np.int64), 0, 3)
        my = np.clip(np.floor((xy[:, 1] - cy * 16.0) / 4.0).astype(np.int64), 0, 3)
        a1_out[pl] = cy * 30 + cx
        a2_out[pl] = my * 4 + mx
    return a1_out, a2_out


def _summarize_v5_bot_telemetry(
    wins: int,
    draws: int,
    losses: int,
    rounds_list: List[int],
    game_stats: Dict[str, List[float]],
    action_hist: np.ndarray,
    total_awake_steps: int,
    action_names: Sequence[str],
    game_scores: Optional[Sequence[float]] = None,
    boot_seed: int = 0,
) -> Dict[str, Any]:
    completed = wins + draws + losses
    wr, lo, hi = wilson_ci(wins + 0.5 * draws, completed)
    r_arr = np.asarray(rounds_list, dtype=np.float64) if rounds_list else np.zeros(1, dtype=np.float64)

    # True game-level non-parametric bootstrap 95% CI over independent P0-seat games (plus Wilson 95% CI)
    if game_scores is not None and len(game_scores) >= 2:
        sc_arr = np.asarray(game_scores, dtype=np.float64)
        rng_b = np.random.default_rng(int(boot_seed) & 0xFFFFFFFF)
        idx_b = rng_b.integers(0, sc_arr.size, size=(5000, sc_arr.size))
        b_means = sc_arr[idx_b].mean(axis=1)
        boot_lo = float(np.percentile(b_means, 2.5))
        boot_hi = float(np.percentile(b_means, 97.5))
    else:
        boot_lo, boot_hi = lo, hi

    def _mean(key: str) -> float:
        vals = game_stats.get(key) or []
        return float(np.mean(vals)) if vals else 0.0

    farm_games = sum(1 for x in game_stats["max_farms"] if x >= 1.0)
    pct_games_with_farm = 100.0 * farm_games / max(completed, 1)
    r18_pct = 100.0 * float(np.sum(r_arr >= 18.0)) / max(completed, 1) if completed > 0 else 0.0
    r20_pct = 100.0 * float(np.sum(r_arr >= 20.0)) / max(completed, 1) if completed > 0 else 0.0
    r25_pct = 100.0 * float(np.sum(r_arr >= 25.0)) / max(completed, 1) if completed > 0 else 0.0

    denom_steps = max(total_awake_steps, 1)
    wait1_pct = 100.0 * float(action_hist[0]) / denom_steps
    wait4_pct = 100.0 * float(action_hist[1]) / denom_steps
    wait12_pct = 100.0 * float(action_hist[2]) / denom_steps

    act_dict: Dict[str, int] = {}
    for idx, cnt in enumerate(action_hist.tolist()):
        if cnt > 0:
            name = action_names[idx] if idx < len(action_names) else f"Act_{idx}"
            act_dict[name] = int(cnt)

    avg_upg_fp1 = round(_mean("upg_farm_p1"), 3)
    avg_max_20 = round(_mean("max_20"), 3)

    return {
        "seat": "P0",
        "completed": int(completed),
        "wins": int(wins),
        "draws": int(draws),
        "losses": int(losses),
        "wr_pct": round(100.0 * wr, 3),
        "ci_lo_pct": round(100.0 * lo, 3),
        "ci_hi_pct": round(100.0 * hi, 3),
        "boot_ci_lo_pct": round(100.0 * boot_lo, 3),
        "boot_ci_hi_pct": round(100.0 * boot_hi, 3),
        "paired_ci_lo_pct": round(100.0 * boot_lo, 3),
        "paired_ci_hi_pct": round(100.0 * boot_hi, 3),
        "avg_round": round(float(np.mean(r_arr)) if completed > 0 else 0.0, 3),
        "median_round": round(float(np.median(r_arr)) if completed > 0 else 0.0, 2),
        "max_round": int(np.max(r_arr)) if completed > 0 else 0,
        "r18_pct": round(r18_pct, 2),
        "r20_pct": round(r20_pct, 2),
        "r25_pct": round(r25_pct, 2),
        "pct_games_with_farm": round(pct_games_with_farm, 2),
        "avg_max_farms": round(_mean("max_farms"), 3),
        "avg_upg_farm_p1": avg_upg_fp1,
        "upg_farm_p1": avg_upg_fp1,
        "avg_max_20": avg_max_20,
        "net_max_20": avg_max_20,
        "avg_farm_places": round(_mean("farm_places"), 3),
        "avg_dart_places": round(_mean("dart_places"), 3),
        "avg_ace_places": round(_mean("ace_places"), 3),
        "avg_sends": round(_mean("sends"), 3),
        "avg_boosts": round(_mean("boosts"), 3),
        "avg_reserves": round(_mean("reserves"), 3),
        "avg_cancel_reserves": round(_mean("cancel_reserves"), 3),
        "avg_set_target": round(_mean("set_target"), 3),
        "avg_set_ace": round(_mean("set_ace"), 3),
        "avg_abilities": round(_mean("abilities"), 3),
        "avg_spikes": round(_mean("spikes"), 3),
        "avg_sells": round(_mean("sells"), 3),
        "wait1_pct": round(wait1_pct, 2),
        "wait4_pct": round(wait4_pct, 2),
        "wait12_pct": round(wait12_pct, 2),
        "total_awake_steps": int(total_awake_steps),
        "action_counts": act_dict,
    }


def _decode_bf16_u16_to_f32(arr_u16: np.ndarray) -> np.ndarray:
    """Bit-exact vectorized CPU decode of IEEE bfloat16 stored as uint16 -> float32 (zero GPU sync)."""
    return (np.asarray(arr_u16, dtype=np.uint32) << np.uint32(16)).view(np.float32)


def _pin_np(
    shape: Tuple[int, ...],
    torch_dtype: Any,
    pin_memory: bool,
    np_view_dtype: Any = None,
) -> Tuple[Any, np.ndarray]:
    """Allocates a pinned host tensor (when `pin_memory=True`) and exposes a zero-copy NumPy view."""
    import torch

    alloc_dtype = torch.int16 if torch_dtype == torch.bfloat16 else torch_dtype
    t_raw = torch.empty(shape, dtype=alloc_dtype, pin_memory=pin_memory)
    arr = t_raw.numpy()
    if np_view_dtype is not None:
        arr = arr.view(np_view_dtype)
    t_out = t_raw.view(torch.bfloat16) if torch_dtype == torch.bfloat16 else t_raw
    return t_out, arr


def _capture_cuda_graph(
    fn: Any,
    save_tensors: Sequence[Any],
    pool: Any = None,
) -> Any:
    """Safely warms up on a side stream, captures `fn` into a static CUDA Graph, and restores `save_tensors`."""
    import torch

    saved = [t.clone() for t in save_tensors]
    cap_s = torch.cuda.Stream()
    cap_s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(cap_s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(cap_s)
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr, pool=pool):
        fn()
    torch.cuda.current_stream().synchronize()
    for t, s_val in zip(save_tensors, saved):
        t.copy_(s_val)
    return gr


def _v5_oracle_eval_step_static(
    model: Any,
    obs_raw: Any,                # (B, V5_OBS_DIM) amp_dtype
    sim2real_mask: Optional[Any],
    tmask_raw: Any,              # (B, V5_NUM_TYPES) bool
    pmask: Any,                  # (B, V5_NUM_PTR_TYPES) int32
    place_bits: Any,             # (B, 3, 2) int64
    map_ids: Any,                # (B,) int64
    awake_mask: Any,             # (B,) bool
    rst_mask: Any,               # (B,) bool (resets h BEFORE forward step)
    h: Any,                      # (1, B, gru_dim) amp_dtype (updated IN-PLACE)
    z: Optional[Any],            # (B, z_dim) amp_dtype or None
    oracle_static_keys: Any,     # (M, 3, 128, ptr_dim) amp_dtype
    oracle_cand_xy: Any,         # (M, 3, 128, 2) f32
    map_summaries: Optional[Any],# (M, map_summary_dim) amp_dtype or None
    bit_masks_64: Any,
    bit_masks_24: Any,
    *,
    greedy: bool,
    forbid_farm: bool,
    disable_reserve: bool,
    wait1_only: bool,
    amp_dtype: Any,
) -> Tuple[Any, Any, Any, Any]:
    """
    100% static-shape, sync-free, CUDA-Graph-safe V5 `oracle_ptr` evaluation step supporting
    both `greedy=True` and `greedy=False` (T=1.0), per-game GRU reset, Semi-MDP GRU freezing,
    sim2real masking, per-seat action masks, `map_summary_dim=0|48`, and `has_ep_locked_feature`.
    Returns `(at_g, arg1_g, t_logits, tm_use)`.
    """
    import torch
    from rl.train_v5 import (
        V5_NUM_PTR_TYPES,
        V5_PTR_TYPE_START,
        _masked_sample_only,
        apply_sim2real_obs_mask,
        unpack_u32_bits_24,
        unpack_u64_bits_128,
    )

    B = int(obs_raw.shape[0])
    use_cuda = bool(obs_raw.is_cuda)
    obs_act = apply_sim2real_obs_mask(obs_raw, sim2real_mask)

    if forbid_farm or disable_reserve or wait1_only:
        tm_use = tmask_raw.clone()
        if forbid_farm:
            tm_use[:, 4] = False
            tm_use[:, 21] = False
        if disable_reserve:
            tm_use[:, 18:24] = False
        if wait1_only:
            tm_use[:, 1:3] = False
    else:
        tm_use = tmask_raw

    ms_step = None
    if int(getattr(model, "map_summary_dim", 0)) > 0:
        if map_summaries is None:
            raise ValueError("map_summaries is required when map_summary_dim > 0")
        if map_summaries.shape[0] == 1:
            ms_step = map_summaries[0:1].expand(B, -1)
        else:
            ms_step = map_summaries.index_select(0, map_ids)

    h_in = torch.where(rst_mask.view(1, B, 1), torch.zeros_like(h), h)
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
        t_logits, _, h_cand = model.forward_actor_step(obs_act, h_in, z=z, map_summary=ms_step, ptr_mask=pmask)

    aw3 = awake_mask.view(1, B, 1)
    h_new = torch.where(aw3, h_cand, h_in)
    h.copy_(h_new)
    h_use = h_new.squeeze(0)

    at_g = _masked_sample_only(t_logits, tm_use, greedy=greedy)

    # Pointer-targeted verbs (6..=19)
    is_ptr = awake_mask & (at_g >= V5_PTR_TYPE_START) & (at_g < V5_PTR_TYPE_START + V5_NUM_PTR_TYPES)
    verbs = (at_g - V5_PTR_TYPE_START).clamp(0, V5_NUM_PTR_TYPES - 1)
    p_bits = pmask.gather(1, verbs.unsqueeze(1)).squeeze(1)
    p_mask = unpack_u32_bits_24(p_bits, bit_masks_24)
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
        p_logits = model.tower_ptr_logits(h_use, obs_act, verbs)
    slot_act = _masked_sample_only(p_logits, p_mask, greedy=greedy)

    # Oracle placement actions (3..=5)
    is_pl = awake_mask & (at_g >= 3) & (at_g <= 5)
    slots = (at_g - 3).clamp(0, 2)
    pb_sel = place_bits.gather(1, slots.view(B, 1, 1).expand(B, 1, 2)).squeeze(1)
    cmask = unpack_u64_bits_128(pb_sel, bit_masks_64)
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
        o_logits = model.oracle_place_logits(h_use, obs_act, slots, map_ids, oracle_static_keys, oracle_cand_xy)
    c_act = _masked_sample_only(o_logits, cmask, greedy=greedy)

    z_i64 = torch.zeros_like(at_g)
    arg1_g = torch.where(is_ptr, slot_act, torch.where(is_pl, c_act, z_i64))
    return at_g, arg1_g, t_logits, tm_use


class _V5OracleSingleGraphRunner:
    """
    Static CUDA Graph + pre-allocated pinned host D2H runner for single-policy V5 `oracle_ptr`
    evaluation (bot matches, standalone `V5PolicyRunner`, parity tests).
    """

    def __init__(
        self,
        model: Any,
        *,
        batch_size: int,
        device: Any,
        amp_dtype: Any,
        sim2real_mask: Optional[Any],
        oracle_static_keys: Any,
        oracle_cand_xy: Any,
        map_summaries: Optional[Any],
        bit_masks_64: Any,
        bit_masks_24: Any,
        z_gpu: Optional[Any],
        greedy: bool,
        forbid_farm: bool,
        disable_reserve: bool,
        wait1_only: bool,
        track_r14_pf_prob: bool = False,
        capture_logits: bool = False,
    ) -> None:
        import torch
        from rl.train_v5 import V5_NUM_PTR_TYPES, V5_NUM_TYPES, V5_OBS_DIM

        B = int(batch_size)
        self.B = B
        self.device = device
        self.amp_dtype = amp_dtype
        self.track_r14_pf_prob = bool(track_r14_pf_prob)
        self.capture_logits = bool(capture_logits)

        self.h = model.init_hidden(B, device, dtype=amp_dtype)
        self.g_obs = torch.zeros((B, V5_OBS_DIM), dtype=amp_dtype, device=device)
        self.g_tm = torch.ones((B, V5_NUM_TYPES), dtype=torch.bool, device=device)
        self.g_pm = torch.ones((B, V5_NUM_PTR_TYPES), dtype=torch.int32, device=device)
        self.g_pb = torch.ones((B, 3, 2), dtype=torch.int64, device=device)
        self.g_mi = torch.zeros((B,), dtype=torch.int64, device=device)
        self.g_aw_u8 = torch.ones((B,), dtype=torch.uint8, device=device)
        self.g_rst = torch.zeros((B,), dtype=torch.bool, device=device)

        self.g_probe_r14 = (
            torch.zeros((B,), dtype=torch.bool, device=device) if self.track_r14_pf_prob else None
        )
        self.g_pf_prob_sum = (
            torch.zeros((), dtype=torch.float64, device=device) if self.track_r14_pf_prob else None
        )
        self.g_t_logits_out = (
            torch.zeros((B, V5_NUM_TYPES), dtype=torch.float32, device=device) if self.capture_logits else None
        )

        self.g_act_pack = torch.zeros((2 * B,), dtype=torch.int64, device=device)
        self.act_d2h_pin, self.act_d2h_np = _pin_np((2 * B,), torch.int64, pin_memory=True)
        self.d2h_event = torch.cuda.Event()
        self.arg2_zeros = np.zeros((B,), dtype=np.int64)

        self._pool = torch.cuda.graph_pool_handle()

        @torch.no_grad()
        def _step_fn() -> None:
            at_g, a1_g, t_logits, tm_use = _v5_oracle_eval_step_static(
                model,
                self.g_obs,
                sim2real_mask,
                self.g_tm,
                self.g_pm,
                self.g_pb,
                self.g_mi,
                self.g_aw_u8 > 0,
                self.g_rst,
                self.h,
                z_gpu,
                oracle_static_keys,
                oracle_cand_xy,
                map_summaries,
                bit_masks_64,
                bit_masks_24,
                greedy=greedy,
                forbid_farm=forbid_farm,
                disable_reserve=disable_reserve,
                wait1_only=wait1_only,
                amp_dtype=amp_dtype,
            )
            self.g_act_pack[:B].copy_(at_g)
            self.g_act_pack[B:].copy_(a1_g)
            if self.g_t_logits_out is not None:
                self.g_t_logits_out.copy_(t_logits.float())
            if self.g_probe_r14 is not None and self.g_pf_prob_sum is not None:
                tl_f = t_logits.float().masked_fill(~tm_use, -1e9)
                p_pf = torch.softmax(tl_f, dim=-1)[:, 4]
                self.g_pf_prob_sum.add_((p_pf * self.g_probe_r14.to(torch.float32)).sum().to(torch.float64))

        save_list = [self.h]
        if self.g_pf_prob_sum is not None:
            save_list.append(self.g_pf_prob_sum)
        # Keep every tensor referenced inside the captured CUDA Graph alive for the runner's lifetime!
        self._keepalive = (
            model,
            sim2real_mask,
            oracle_static_keys,
            oracle_cand_xy,
            map_summaries,
            bit_masks_64,
            bit_masks_24,
            z_gpu,
            _step_fn,
        )
        self.graph = _capture_cuda_graph(_step_fn, save_list, pool=self._pool)

    def reset_state(self) -> None:
        self.h.zero_()
        self.g_rst.zero_()
        if self.g_pf_prob_sum is not None:
            self.g_pf_prob_sum.zero_()

    def read_pf_prob_sum(self) -> float:
        if self.g_pf_prob_sum is None:
            return 0.0
        return float(self.g_pf_prob_sum.item())

    def step(
        self,
        obs_pin: Any,
        tm_pin: Any,
        pm_pin: Any,
        pb_pin: Any,
        mi_pin: Any,
        aw_pin: Any,
        rst_pin: Any,
        probe_r14_pin: Optional[Any] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        self.g_obs.copy_(obs_pin, non_blocking=True)
        self.g_tm.copy_(tm_pin, non_blocking=True)
        self.g_pm.copy_(pm_pin, non_blocking=True)
        self.g_pb.copy_(pb_pin, non_blocking=True)
        self.g_mi.copy_(mi_pin, non_blocking=True)
        self.g_aw_u8.copy_(aw_pin, non_blocking=True)
        self.g_rst.copy_(rst_pin, non_blocking=True)
        if self.g_probe_r14 is not None and probe_r14_pin is not None:
            self.g_probe_r14.copy_(probe_r14_pin, non_blocking=True)
        self.graph.replay()
        self.act_d2h_pin.copy_(self.g_act_pack, non_blocking=True)
        self.d2h_event.record()
        self.d2h_event.synchronize()
        B = self.B
        return self.act_d2h_np[:B], self.act_d2h_np[B:], self.arg2_zeros


class _V5OracleDualGraphRunner:
    """
    Single fused static CUDA Graph executing BOTH P0 and P1 V5 `oracle_ptr` policies in one
    replay + one packed `(4*B,)` D2H transfer (with optional compact 46-dim P1 GPU reconstruction).
    """

    def __init__(
        self,
        model_p0: Any,
        model_p1: Any,
        *,
        batch_size: int,
        device: Any,
        amp_dtype: Any,
        sim2real_mask: Optional[Any],
        oracle_keys_p0: Any,
        oracle_keys_p1: Any,
        oracle_cand_xy: Any,
        map_summaries: Optional[Any],
        bit_masks_64: Any,
        bit_masks_24: Any,
        z0_gpu: Optional[Any],
        z1_gpu: Optional[Any],
        greedy: bool,
        forbid_farm_p0: bool,
        forbid_farm_p1: bool,
        disable_reserve_p0: bool,
        disable_reserve_p1: bool,
        wait1_only_p0: bool,
        wait1_only_p1: bool,
        use_compact_p1: bool = True,
        track_r14_pf_prob_seat: Optional[int] = None,
        capture_logits: bool = False,
    ) -> None:
        import torch
        from rl.train_v5 import (
            V5_NUM_PTR_TYPES,
            V5_NUM_TYPES,
            V5_OBS_DIM,
            V5_P1_COMPACT_DIM,
            _make_v5_swap_cols,
            reconstruct_v5_p1_from_compact,
        )

        B = int(batch_size)
        self.B = B
        self.device = device
        self.amp_dtype = amp_dtype
        self.use_compact_p1 = bool(use_compact_p1)
        self.track_r14_pf_prob_seat = track_r14_pf_prob_seat
        self.capture_logits = bool(capture_logits)

        self.h0 = model_p0.init_hidden(B, device, dtype=amp_dtype)
        self.h1 = model_p1.init_hidden(B, device, dtype=amp_dtype)

        self.g_obs0 = torch.zeros((B, V5_OBS_DIM), dtype=amp_dtype, device=device)
        self.g_obs1 = torch.zeros(
            (B, V5_P1_COMPACT_DIM if self.use_compact_p1 else V5_OBS_DIM),
            dtype=amp_dtype,
            device=device,
        )
        self.g_tm0 = torch.ones((B, V5_NUM_TYPES), dtype=torch.bool, device=device)
        self.g_tm1 = torch.ones((B, V5_NUM_TYPES), dtype=torch.bool, device=device)
        self.g_pm0 = torch.ones((B, V5_NUM_PTR_TYPES), dtype=torch.int32, device=device)
        self.g_pm1 = torch.ones((B, V5_NUM_PTR_TYPES), dtype=torch.int32, device=device)
        self.g_pb0 = torch.ones((B, 3, 2), dtype=torch.int64, device=device)
        self.g_pb1 = torch.ones((B, 3, 2), dtype=torch.int64, device=device)
        self.g_mi = torch.zeros((B,), dtype=torch.int64, device=device)
        self.g_aw0_u8 = torch.ones((B,), dtype=torch.uint8, device=device)
        self.g_aw1_u8 = torch.ones((B,), dtype=torch.uint8, device=device)
        self.g_rst = torch.zeros((B,), dtype=torch.bool, device=device)

        if self.use_compact_p1:
            v4_swap_cols, tail_swap_cols = _make_v5_swap_cols(device)
        else:
            v4_swap_cols = tail_swap_cols = None

        self.g_probe_r14 = (
            torch.zeros((B,), dtype=torch.bool, device=device)
            if track_r14_pf_prob_seat in (0, 1)
            else None
        )
        self.g_pf_prob_sum = (
            torch.zeros((), dtype=torch.float64, device=device)
            if track_r14_pf_prob_seat in (0, 1)
            else None
        )
        self.g_t0_logits_out = (
            torch.zeros((B, V5_NUM_TYPES), dtype=torch.float32, device=device) if self.capture_logits else None
        )
        self.g_t1_logits_out = (
            torch.zeros((B, V5_NUM_TYPES), dtype=torch.float32, device=device) if self.capture_logits else None
        )

        self.g_act_pack = torch.zeros((4 * B,), dtype=torch.int64, device=device)
        self.act_d2h_pin, self.act_d2h_np = _pin_np((4 * B,), torch.int64, pin_memory=True)
        self.d2h_event = torch.cuda.Event()
        self.arg2_zeros = np.zeros((B,), dtype=np.int64)
        self._pool = torch.cuda.graph_pool_handle()

        @torch.no_grad()
        def _step_fn() -> None:
            obs1_full = (
                reconstruct_v5_p1_from_compact(self.g_obs0, self.g_obs1, v4_swap_cols, tail_swap_cols)
                if self.use_compact_p1
                else self.g_obs1
            )
            at0, a10, tl0, tm0_u = _v5_oracle_eval_step_static(
                model_p0,
                self.g_obs0,
                sim2real_mask,
                self.g_tm0,
                self.g_pm0,
                self.g_pb0,
                self.g_mi,
                self.g_aw0_u8 > 0,
                self.g_rst,
                self.h0,
                z0_gpu,
                oracle_keys_p0,
                oracle_cand_xy,
                map_summaries,
                bit_masks_64,
                bit_masks_24,
                greedy=greedy,
                forbid_farm=forbid_farm_p0,
                disable_reserve=disable_reserve_p0,
                wait1_only=wait1_only_p0,
                amp_dtype=amp_dtype,
            )
            at1, a11, tl1, tm1_u = _v5_oracle_eval_step_static(
                model_p1,
                obs1_full,
                sim2real_mask,
                self.g_tm1,
                self.g_pm1,
                self.g_pb1,
                self.g_mi,
                self.g_aw1_u8 > 0,
                self.g_rst,
                self.h1,
                z1_gpu,
                oracle_keys_p1,
                oracle_cand_xy,
                map_summaries,
                bit_masks_64,
                bit_masks_24,
                greedy=greedy,
                forbid_farm=forbid_farm_p1,
                disable_reserve=disable_reserve_p1,
                wait1_only=wait1_only_p1,
                amp_dtype=amp_dtype,
            )
            self.g_act_pack[0:B].copy_(at0)
            self.g_act_pack[B : 2 * B].copy_(a10)
            self.g_act_pack[2 * B : 3 * B].copy_(at1)
            self.g_act_pack[3 * B : 4 * B].copy_(a11)
            if self.g_t0_logits_out is not None and self.g_t1_logits_out is not None:
                self.g_t0_logits_out.copy_(tl0.float())
                self.g_t1_logits_out.copy_(tl1.float())
            if self.g_probe_r14 is not None and self.g_pf_prob_sum is not None:
                tl_s, tm_s = (tl0, tm0_u) if track_r14_pf_prob_seat == 0 else (tl1, tm1_u)
                tl_f = tl_s.float().masked_fill(~tm_s, -1e9)
                p_pf = torch.softmax(tl_f, dim=-1)[:, 4]
                self.g_pf_prob_sum.add_((p_pf * self.g_probe_r14.to(torch.float32)).sum().to(torch.float64))

        save_list = [self.h0, self.h1]
        if self.g_pf_prob_sum is not None:
            save_list.append(self.g_pf_prob_sum)
        # Keep every tensor referenced inside the captured CUDA Graph alive for the runner's lifetime!
        self._keepalive = (
            model_p0,
            model_p1,
            sim2real_mask,
            oracle_keys_p0,
            oracle_keys_p1,
            oracle_cand_xy,
            map_summaries,
            bit_masks_64,
            bit_masks_24,
            z0_gpu,
            z1_gpu,
            v4_swap_cols,
            tail_swap_cols,
            _step_fn,
        )
        self.graph = _capture_cuda_graph(_step_fn, save_list, pool=self._pool)

    def reset_state(self) -> None:
        self.h0.zero_()
        self.h1.zero_()
        self.g_rst.zero_()
        if self.g_pf_prob_sum is not None:
            self.g_pf_prob_sum.zero_()

    def read_pf_prob_sum(self) -> float:
        if self.g_pf_prob_sum is None:
            return 0.0
        return float(self.g_pf_prob_sum.item())

    def step(
        self,
        obs0_pin: Any,
        tm0_pin: Any,
        pm0_pin: Any,
        pb0_pin: Any,
        aw0_pin: Any,
        obs1_pin: Any,
        tm1_pin: Any,
        pm1_pin: Any,
        pb1_pin: Any,
        aw1_pin: Any,
        mi_pin: Any,
        rst_pin: Any,
        probe_r14_pin: Optional[Any] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        self.g_obs0.copy_(obs0_pin, non_blocking=True)
        self.g_obs1.copy_(obs1_pin, non_blocking=True)
        self.g_tm0.copy_(tm0_pin, non_blocking=True)
        self.g_tm1.copy_(tm1_pin, non_blocking=True)
        self.g_pm0.copy_(pm0_pin, non_blocking=True)
        self.g_pm1.copy_(pm1_pin, non_blocking=True)
        self.g_pb0.copy_(pb0_pin, non_blocking=True)
        self.g_pb1.copy_(pb1_pin, non_blocking=True)
        self.g_mi.copy_(mi_pin, non_blocking=True)
        self.g_aw0_u8.copy_(aw0_pin, non_blocking=True)
        self.g_aw1_u8.copy_(aw1_pin, non_blocking=True)
        self.g_rst.copy_(rst_pin, non_blocking=True)
        if self.g_probe_r14 is not None and probe_r14_pin is not None:
            self.g_probe_r14.copy_(probe_r14_pin, non_blocking=True)
        self.graph.replay()
        self.act_d2h_pin.copy_(self.g_act_pack, non_blocking=True)
        self.d2h_event.record()
        self.d2h_event.synchronize()
        B = self.B
        return (
            self.act_d2h_np[0:B],
            self.act_d2h_np[B : 2 * B],
            self.arg2_zeros,
            self.act_d2h_np[2 * B : 3 * B],
            self.act_d2h_np[3 * B : 4 * B],
            self.arg2_zeros,
        )


def evaluate_v5_vs_bot(
    model: Any,
    data_dir: str,
    map_paths: List[str],
    bot_mode: int,
    n_games: int,
    batch_size: int,
    frame_skip: int,
    max_ticks: int,
    greedy: bool,
    sim2real_mask: Optional[Any],
    device: Any,
    amp_dtype: Any,
    strategy_z: str = "",
    forbid_farm: bool = False,
    forbid_subbrf_farm_p2: bool = False,
    disable_reserve: bool = False,
    wait1_only: bool = False,
    seed: int = 0,
    use_cuda_graph: bool = True,
) -> Dict[str, Any]:
    import torch
    import btdb_env
    from rl.train_v5 import (
        NUM_TOWER_SLOTS, OWN_TOWERS_END, OWN_TOWERS_START, SPATIAL_WORDS, TOWER_FEAT_DIM,
        V5_ACTION_NAMES, V5_NUM_PTR_TYPES, V5_NUM_TYPES, V5_OBS_DIM, V5_ORACLE_K_DEFAULT,
        _make_bit_masks_16, _make_bit_masks_24, _make_bit_masks_64, act_v5_batch,
        apply_sim2real_obs_mask, make_strategy_z_tensor,
    )

    place_mode = model.spatial_arch
    eff_batch = max(1, min(int(batch_size), int(n_games)))
    use_cuda = device.type == "cuda"
    z_gpu = make_strategy_z_tensor(strategy_z, eff_batch, int(getattr(model, "z_dim", 0)), device, amp_dtype) if strategy_z else None
    env_seed = (int(seed) * 1000003 + int(bot_mode) * 97 + 1) & 0xFFFFFFFFFFFFFFFF
    env = btdb_env.VecOffsideEnv(
        data_dir, eff_batch, frame_skip, max_ticks, bot_mode, 0.0, False, map_paths, 0, True, False, env_seed
    )
    if disable_reserve:
        env.set_disable_reserve(True)
    if wait1_only:
        env.set_wait1_only(True)
    if hasattr(env, "set_forbid_subbrf_farm_p2_split"):
        env.set_forbid_subbrf_farm_p2_split(bool(forbid_subbrf_farm_p2), False)
    elif forbid_subbrf_farm_p2 and hasattr(env, "set_forbid_subbrf_farm_p2"):
        env.set_forbid_subbrf_farm_p2(True)

    bit_masks_64 = _make_bit_masks_64(device)
    bit_masks_24 = _make_bit_masks_24(device)
    bit_masks_16 = _make_bit_masks_16(device)

    with torch.no_grad():
        map_summaries_g = None
        if place_mode == "oracle_ptr":
            cf_np, cxy_np = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
            cand_feats_g = torch.from_numpy(cf_np).to(device, dtype=amp_dtype)
            map_summaries_g = build_cand_map_summary(cand_feats_g).to(device=device, dtype=amp_dtype)
            oracle_keys = model.encode_oracle_static_keys(cand_feats_g)
            cand_xy_g = torch.from_numpy(cxy_np).to(device, dtype=torch.float32)
            static_grid = None
        else:
            oracle_keys = cand_xy_g = None
            if int(getattr(model, "map_summary_dim", 0)) > 0:
                cf_np, _ = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
                cand_feats_g = torch.from_numpy(cf_np).to(device, dtype=amp_dtype)
                map_summaries_g = build_cand_map_summary(cand_feats_g).to(device=device, dtype=amp_dtype)
            sp_tab = torch.from_numpy(env.map_spatial_table()).to(device, dtype=amp_dtype)
            static_grid = model.build_static_map_grid(sp_tab)

    obs_pin, obs_np = _pin_np((eff_batch, V5_OBS_DIM), torch.bfloat16, use_cuda, np.uint16)
    tm_pin, tm_np = _pin_np((eff_batch, V5_NUM_TYPES), torch.bool, use_cuda)
    pm_pin, pm_np = _pin_np((eff_batch, V5_NUM_PTR_TYPES), torch.int32, use_cuda, np.uint32)
    if place_mode == "oracle_ptr":
        pb_pin, cand_np = _pin_np((eff_batch, 3, 2), torch.int64, use_cuda, np.uint64)
        cb_np = None
    else:
        pb_pin, cb_np = _pin_np((eff_batch, 3, SPATIAL_WORDS), torch.int64, use_cuda, np.uint64)
        cand_np = None
    rew_np = np.empty((eff_batch,), dtype=np.float32)
    done_np = np.empty((eff_batch,), dtype=np.float32)
    rnd_np = np.empty((eff_batch,), dtype=np.int32)
    win_np = np.empty((eff_batch,), dtype=np.int32)
    aw_pin, aw_np = _pin_np((eff_batch,), torch.uint8, use_cuda)
    aw_np.fill(1)
    dt_np = np.ones((eff_batch,), dtype=np.uint8)
    mids_pin, mids_np = _pin_np((eff_batch,), torch.int64, use_cuda)
    rst_pin, rst_np = _pin_np((eff_batch,), torch.bool, use_cuda)
    rst_np.fill(False)

    cg_runner: Optional[_V5OracleSingleGraphRunner] = None
    if bool(use_cuda_graph) and use_cuda and place_mode == "oracle_ptr":
        cg_runner = _V5OracleSingleGraphRunner(
            model,
            batch_size=eff_batch,
            device=device,
            amp_dtype=amp_dtype,
            sim2real_mask=sim2real_mask,
            oracle_static_keys=oracle_keys,
            oracle_cand_xy=cand_xy_g,
            map_summaries=map_summaries_g,
            bit_masks_64=bit_masks_64,
            bit_masks_24=bit_masks_24,
            z_gpu=z_gpu,
            greedy=bool(greedy),
            forbid_farm=bool(forbid_farm),
            disable_reserve=bool(disable_reserve),
            wait1_only=bool(wait1_only),
            track_r14_pf_prob=False,
        )

    wins = draws = losses = 0
    rounds_list: List[int] = []
    game_scores: List[float] = []
    stat_keys = (
        "max_farms", "upg_farm_p1", "max_20", "farm_places", "dart_places", "ace_places", "sends", "boosts",
        "reserves", "cancel_reserves", "set_target", "set_ace", "abilities", "spikes", "sells",
    )
    game_stats: Dict[str, List[float]] = {k: [] for k in stat_keys}
    action_hist = np.zeros((V5_NUM_TYPES,), dtype=np.int64)
    total_awake_steps = 0
    max_steps = (max_ticks // max(frame_skip, 1)) + 16
    remaining = int(n_games)
    v5_is_send = np.asarray([str(nm).startswith("Send") for nm in V5_ACTION_NAMES], dtype=np.bool_)

    with torch.no_grad():
        while remaining > 0:
            take = min(eff_batch, remaining)
            env.reset_v5_into_bf16(
                obs_np, tm_np, pm_np,
                place_mode=place_mode,
                cand_bits_p0=cand_np,
                coarse_bits_p0=cb_np,
                map_ids=mids_np,
            )
            aw_np.fill(1)
            rst_np.fill(False)
            if cg_runner is not None:
                cg_runner.reset_state()
                h = None
            else:
                h = model.init_hidden(eff_batch, device, dtype=amp_dtype)

            finished = np.zeros(eff_batch, dtype=bool)
            if take < eff_batch:
                finished[take:] = True

            counters = {k: np.zeros(eff_batch, dtype=np.int32) for k in stat_keys}
            prev_is_farm = np.zeros((eff_batch, NUM_TOWER_SLOTS), dtype=bool)
            prev_p1 = np.zeros((eff_batch, NUM_TOWER_SLOTS), dtype=np.int32)
            has_prev_step = np.zeros(eff_batch, dtype=bool)

            for _ in range(max_steps):
                aw_bool = aw_np > 0

                # Track exact live simultaneous Farms, 2-0+ Plantations & Farm P1 upgrades directly from CPU obs_np (zero GPU sync!)
                tw_u16 = obs_np[:, OWN_TOWERS_START:OWN_TOWERS_END].reshape(eff_batch, NUM_TOWER_SLOTS, TOWER_FEAT_DIM)
                cur_is_farm = (_decode_bf16_u16_to_f32(tw_u16[..., 0]) > 0.5) & (_decode_bf16_u16_to_f32(tw_u16[..., 2]) > 0.5)
                cur_p1 = np.rint(_decode_bf16_u16_to_f32(tw_u16[..., 6]) * 4.0).astype(np.int32)
                cur_farms_live = cur_is_farm.sum(axis=1).astype(np.int32)
                cur_f20_live = (cur_is_farm & (cur_p1 >= 2)).sum(axis=1).astype(np.int32)
                active_env = ~finished
                np.maximum(counters["max_farms"], cur_farms_live * active_env, out=counters["max_farms"])
                np.maximum(counters["max_20"], cur_f20_live * active_env, out=counters["max_20"])
                same_live = active_env & has_prev_step
                if same_live.any():
                    s_idx = np.flatnonzero(same_live)
                    delta_fp1 = np.maximum(0, cur_p1[s_idx] - prev_p1[s_idx]) * (prev_is_farm[s_idx] & cur_is_farm[s_idx])
                    counters["upg_farm_p1"][s_idx] += delta_fp1.sum(axis=1).astype(np.int32)
                prev_is_farm = cur_is_farm
                prev_p1 = cur_p1
                has_prev_step |= active_env

                if cg_runner is not None:
                    at_np, arg1_np, arg2_np = cg_runner.step(
                        obs_pin, tm_pin, pm_pin, pb_pin, mids_pin, aw_pin, rst_pin
                    )
                else:
                    obs_priv_g = obs_pin.to(device, dtype=amp_dtype, non_blocking=use_cuda)
                    obs_act_g = apply_sim2real_obs_mask(obs_priv_g, sim2real_mask)
                    tm_g = tm_pin.to(device, non_blocking=use_cuda)
                    if forbid_farm:
                        tm_g[:, 4] = False
                        tm_g[:, 21] = False
                    pm_g = pm_pin.to(device, non_blocking=use_cuda)
                    pb_g = pb_pin.to(device, non_blocking=use_cuda)
                    mi_g = mids_pin.to(device, non_blocking=use_cuda)
                    aw_g = aw_pin.to(device, non_blocking=use_cuda) > 0
                    out = _call_act_v5_batch_with_map_summaries(
                        act_v5_batch,
                        map_summaries=map_summaries_g,
                        model=model,
                        env=env,
                        player_idx=0,
                        env_indices_np=None,
                        obs_actor_gpu=obs_act_g,
                        obs_priv_gpu=None,
                        tmask_gpu=tm_g,
                        pmask_gpu=pm_g,
                        place_bits_gpu=pb_g,
                        map_ids_gpu=mi_g,
                        awake_mask_gpu=aw_g,
                        awake_mask_cpu=aw_bool,
                        h=h,
                        hc=None,
                        bit_masks_64=bit_masks_64,
                        bit_masks_24=bit_masks_24,
                        bit_masks_16=bit_masks_16,
                        oracle_static_keys=oracle_keys,
                        oracle_cand_xy=cand_xy_g,
                        static_map_grid=static_grid,
                        z_gpu=z_gpu,
                        greedy=greedy,
                        compute_logp=False,
                        amp_dtype=amp_dtype,
                    )
                    h = out["h"]
                    at_np = out["at_np"]
                    arg1_np = out["arg1_np"]
                    arg2_np = out["arg2_np"]

                active_aw = active_env & aw_bool
                direct_ufp1_step = np.zeros(eff_batch, dtype=np.int32)
                if active_aw.any():
                    a_act = at_np[active_aw]
                    total_awake_steps += int(a_act.size)
                    action_hist += np.bincount(a_act, minlength=V5_NUM_TYPES)

                    counters["dart_places"] += (active_aw & (at_np == 3))
                    counters["farm_places"] += (active_aw & (at_np == 4))
                    counters["ace_places"] += (active_aw & (at_np == 5))
                    counters["sells"] += (active_aw & (at_np == 8))
                    counters["set_target"] += (active_aw & (at_np >= 9) & (at_np <= 12))
                    counters["set_ace"] += (active_aw & (at_np >= 13) & (at_np <= 15))
                    counters["abilities"] += (active_aw & (at_np == 16))
                    counters["reserves"] += (active_aw & (at_np >= 18) & (at_np <= 22))
                    counters["cancel_reserves"] += (active_aw & (at_np == 23))
                    counters["boosts"] += (active_aw & ((at_np == 24) | (at_np == 25)))
                    counters["spikes"] += (active_aw & ((at_np == 26) | (at_np == 27)))
                    counters["sends"] += (active_aw & v5_is_send[at_np])
                    u1_idx = np.flatnonzero(active_aw & (at_np == 6))
                    if u1_idx.size > 0:
                        sl_u1 = np.clip(arg1_np[u1_idx], 0, NUM_TOWER_SLOTS - 1)
                        direct_ufp1_step[u1_idx[cur_is_farm[u1_idx, sl_u1]]] = 1

                env.step_v5_into_bf16(
                    at_np, arg1_np, arg2_np,
                    None, None, None,
                    obs_np, tm_np, pm_np,
                    rew_np, done_np, rnd_np, win_np, aw_np, dt_np,
                    place_mode=place_mode,
                    cand_bits_p0=cand_np,
                    coarse_bits_p0=cb_np,
                    map_ids=mids_np,
                )

                done_mask = done_np > 0.5
                if cg_runner is not None:
                    rst_np[:] = done_mask
                if done_mask.any():
                    just_done = done_mask & (~finished)
                    if just_done.any():
                        for i in np.flatnonzero(just_done):
                            if direct_ufp1_step[i] > 0:
                                counters["upg_farm_p1"][i] += direct_ufp1_step[i]
                            finished[i] = True
                            has_prev_step[i] = False
                            rounds_list.append(int(rnd_np[i]))
                            wc = int(win_np[i])
                            if wc > 0:
                                wins += 1
                                game_scores.append(1.0)
                            elif wc < 0:
                                losses += 1
                                game_scores.append(0.0)
                            else:
                                draws += 1
                                game_scores.append(0.5)
                            for k in stat_keys:
                                game_stats[k].append(float(counters[k][i]))
                    if cg_runner is None:
                        h[:, torch.from_numpy(done_mask).to(device), :] = 0.0

                if finished.all():
                    break

            remaining -= take

    if cg_runner is not None:
        del cg_runner

    return _summarize_v5_bot_telemetry(
        wins, draws, losses, rounds_list, game_stats, action_hist, total_awake_steps, V5_ACTION_NAMES,
        game_scores=game_scores, boot_seed=int(seed) + int(bot_mode) * 131,
    )


def evaluate_v5_h2h_half(
    model_p0: Any,
    model_p1: Any,
    data_dir: str,
    map_paths: List[str],
    n_games: int,
    batch_size: int,
    frame_skip: int,
    max_ticks: int,
    greedy: bool,
    sim2real_mask: Optional[Any],
    device: Any,
    amp_dtype: Any,
    z_p0: str = "",
    z_p1: str = "",
    forbid_farm_p0: bool = False,
    forbid_farm_p1: bool = False,
    forbid_subbrf_farm_p2_p0: bool = False,
    forbid_subbrf_farm_p2_p1: bool = False,
    disable_reserve_p0: bool = False,
    disable_reserve_p1: bool = False,
    wait1_only_p0: bool = False,
    wait1_only_p1: bool = False,
    seed: int = 0,
    use_cuda_graph: bool = True,
) -> Dict[str, Any]:
    """
    Runs `n_games` batched GPU matches with `model_p0` as P0 vs `model_p1` as P1.
    Supports BOTH same-arch (`oracle_ptr` vs `oracle_ptr`, `resunet_micro` vs `resunet_micro`)
    AND mixed-arch (`oracle_ptr` vs `resunet_micro` simultaneously), plus per-side `z`!
    Uses static CUDA Graph inference + pinned host buffers + compact P1 obs reconstruction
    when running `oracle_ptr` vs `oracle_ptr` on CUDA (with clean eager fallback).
    """
    import torch
    import btdb_env
    from rl.train_v5 import (
        SPATIAL_WORDS, V5_NUM_PTR_TYPES, V5_NUM_TYPES, V5_OBS_DIM, V5_ORACLE_K_DEFAULT,
        V5_P1_COMPACT_DIM,
        _make_bit_masks_16, _make_bit_masks_24, _make_bit_masks_64, act_v5_batch,
        apply_sim2real_obs_mask, make_strategy_z_tensor,
    )

    if n_games <= 0:
        return {"completed": 0, "p0_wins": 0, "draws": 0, "p1_wins": 0, "rounds": [], "p0_scores": []}

    arch0 = model_p0.spatial_arch
    arch1 = model_p1.spatial_arch
    mixed_arch = (arch0 != arch1)
    env_place_mode = "resunet_micro" if mixed_arch else arch0
    use_cuda = device.type == "cuda"
    use_cg = bool(use_cuda_graph) and use_cuda and (arch0 == "oracle_ptr") and (arch1 == "oracle_ptr")

    eff_batch = max(1, min(int(batch_size), int(n_games)))
    z0_gpu = make_strategy_z_tensor(z_p0, eff_batch, int(getattr(model_p0, "z_dim", 0)), device, amp_dtype) if z_p0 else None
    z1_gpu = make_strategy_z_tensor(z_p1, eff_batch, int(getattr(model_p1, "z_dim", 0)), device, amp_dtype) if z_p1 else None
    env = btdb_env.VecOffsideEnv(
        data_dir, eff_batch, frame_skip, max_ticks, 0, 0.0, False, map_paths, 0, True, False, int(seed) & 0xFFFFFFFFFFFFFFFF
    )
    if disable_reserve_p0 and disable_reserve_p1:
        env.set_disable_reserve(True)
    if hasattr(env, "set_wait1_only_split"):
        env.set_wait1_only_split(bool(wait1_only_p0), bool(wait1_only_p1))
    elif wait1_only_p0 and wait1_only_p1:
        env.set_wait1_only(True)
    if hasattr(env, "set_forbid_subbrf_farm_p2_split"):
        env.set_forbid_subbrf_farm_p2_split(bool(forbid_subbrf_farm_p2_p0), bool(forbid_subbrf_farm_p2_p1))
    elif forbid_subbrf_farm_p2_p0 and forbid_subbrf_farm_p2_p1 and hasattr(env, "set_forbid_subbrf_farm_p2"):
        env.set_forbid_subbrf_farm_p2(True)

    bit_masks_64 = _make_bit_masks_64(device)
    bit_masks_24 = _make_bit_masks_24(device)
    bit_masks_16 = _make_bit_masks_16(device)

    need_oracle = (arch0 == "oracle_ptr") or (arch1 == "oracle_ptr")
    need_resunet = (arch0 == "resunet_micro") or (arch1 == "resunet_micro")

    with torch.no_grad():
        cand_feats_g = cand_xy_g = cand_xy_np = map_summaries_g = None
        need_map_summary = (
            need_oracle
            or int(getattr(model_p0, "map_summary_dim", 0)) > 0
            or int(getattr(model_p1, "map_summary_dim", 0)) > 0
        )
        if need_map_summary:
            cf_np, cxy_np = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
            cand_xy_np = cxy_np
            cand_feats_g = torch.from_numpy(cf_np).to(device, dtype=amp_dtype)
            map_summaries_g = build_cand_map_summary(cand_feats_g).to(device=device, dtype=amp_dtype)
            cand_xy_g = torch.from_numpy(cxy_np).to(device, dtype=torch.float32)

        sp_tab = torch.from_numpy(env.map_spatial_table()).to(device, dtype=amp_dtype) if need_resunet else None

        ok0 = model_p0.encode_oracle_static_keys(cand_feats_g) if arch0 == "oracle_ptr" else None
        ok1 = model_p1.encode_oracle_static_keys(cand_feats_g) if arch1 == "oracle_ptr" else None
        sg0 = model_p0.build_static_map_grid(sp_tab) if arch0 == "resunet_micro" else None
        sg1 = model_p1.build_static_map_grid(sp_tab) if arch1 == "resunet_micro" else None

    obs0_pin, obs0_np = _pin_np((eff_batch, V5_OBS_DIM), torch.bfloat16, use_cuda, np.uint16)
    tm0_pin, tm0_np = _pin_np((eff_batch, V5_NUM_TYPES), torch.bool, use_cuda)
    pm0_pin, pm0_np = _pin_np((eff_batch, V5_NUM_PTR_TYPES), torch.int32, use_cuda, np.uint32)
    obs1_cols = V5_P1_COMPACT_DIM if use_cg else V5_OBS_DIM
    obs1_pin, obs1_np = _pin_np((eff_batch, obs1_cols), torch.bfloat16, use_cuda, np.uint16)
    tm1_pin, tm1_np = _pin_np((eff_batch, V5_NUM_TYPES), torch.bool, use_cuda)
    pm1_pin, pm1_np = _pin_np((eff_batch, V5_NUM_PTR_TYPES), torch.int32, use_cuda, np.uint32)

    if env_place_mode == "oracle_ptr":
        pb0_pin, cand0_np = _pin_np((eff_batch, 3, 2), torch.int64, use_cuda, np.uint64)
        pb1_pin, cand1_np = _pin_np((eff_batch, 3, 2), torch.int64, use_cuda, np.uint64)
        cb0_np = cb1_np = None
    else:
        pb0_pin, cb0_np = _pin_np((eff_batch, 3, SPATIAL_WORDS), torch.int64, use_cuda, np.uint64)
        pb1_pin, cb1_np = _pin_np((eff_batch, 3, SPATIAL_WORDS), torch.int64, use_cuda, np.uint64)
        cand0_np = cand1_np = None

    rew_np = np.empty((eff_batch,), dtype=np.float32)
    done_np = np.empty((eff_batch,), dtype=np.float32)
    rnd_np = np.empty((eff_batch,), dtype=np.int32)
    win_np = np.empty((eff_batch,), dtype=np.int32)
    aw0_pin, aw0_np = _pin_np((eff_batch,), torch.uint8, use_cuda)
    aw0_np.fill(1)
    dt0_np = np.ones((eff_batch,), dtype=np.uint8)
    aw1_pin, aw1_np = _pin_np((eff_batch,), torch.uint8, use_cuda)
    aw1_np.fill(1)
    dt1_np = np.ones((eff_batch,), dtype=np.uint8)
    mids_pin, mids_np = _pin_np((eff_batch,), torch.int64, use_cuda)
    rst_pin, rst_np = _pin_np((eff_batch,), torch.bool, use_cuda)
    rst_np.fill(False)

    cg_dual: Optional[_V5OracleDualGraphRunner] = None
    if use_cg:
        cg_dual = _V5OracleDualGraphRunner(
            model_p0,
            model_p1,
            batch_size=eff_batch,
            device=device,
            amp_dtype=amp_dtype,
            sim2real_mask=sim2real_mask,
            oracle_keys_p0=ok0,
            oracle_keys_p1=ok1,
            oracle_cand_xy=cand_xy_g,
            map_summaries=map_summaries_g,
            bit_masks_64=bit_masks_64,
            bit_masks_24=bit_masks_24,
            z0_gpu=z0_gpu,
            z1_gpu=z1_gpu,
            greedy=bool(greedy),
            forbid_farm_p0=bool(forbid_farm_p0),
            forbid_farm_p1=bool(forbid_farm_p1),
            disable_reserve_p0=bool(disable_reserve_p0),
            disable_reserve_p1=bool(disable_reserve_p1),
            wait1_only_p0=bool(wait1_only_p0),
            wait1_only_p1=bool(wait1_only_p1),
            use_compact_p1=True,
            track_r14_pf_prob_seat=None,
        )

    p0_wins = draws = p1_wins = 0
    slot_rounds = np.zeros((int(n_games),), dtype=np.int32)
    slot_p0_scores = np.full((int(n_games),), 0.5, dtype=np.float64)
    slot_filled = np.zeros((int(n_games),), dtype=bool)
    max_steps = (max_ticks // max(frame_skip, 1)) + 16
    remaining = int(n_games)
    batch_offset = 0

    with torch.no_grad():
        while remaining > 0:
            take = min(eff_batch, remaining)
            env.reset_v5_into_bf16(
                obs0_np, tm0_np, pm0_np,
                place_mode=env_place_mode,
                cand_bits_p0=cand0_np,
                coarse_bits_p0=cb0_np,
                obs_p1=obs1_np,
                type_mask_p1=tm1_np,
                ptr_mask_p1=pm1_np,
                cand_bits_p1=cand1_np,
                coarse_bits_p1=cb1_np,
                map_ids=mids_np,
            )
            aw0_np.fill(1)
            aw1_np.fill(1)
            rst_np.fill(False)
            if cg_dual is not None:
                cg_dual.reset_state()
                h0 = h1 = None
            else:
                h0 = model_p0.init_hidden(eff_batch, device, dtype=amp_dtype)
                h1 = model_p1.init_hidden(eff_batch, device, dtype=amp_dtype)

            finished = np.zeros(eff_batch, dtype=bool)
            if take < eff_batch:
                finished[take:] = True

            for _ in range(max_steps):
                if cg_dual is not None:
                    at0, a10, a20, at1, a11, a21 = cg_dual.step(
                        obs0_pin, tm0_pin, pm0_pin, pb0_pin, aw0_pin,
                        obs1_pin, tm1_pin, pm1_pin, pb1_pin, aw1_pin,
                        mids_pin, rst_pin,
                    )
                else:
                    o0_priv = obs0_pin.to(device, dtype=amp_dtype, non_blocking=use_cuda)
                    o1_priv = obs1_pin.to(device, dtype=amp_dtype, non_blocking=use_cuda)
                    o0_act = apply_sim2real_obs_mask(o0_priv, sim2real_mask)
                    o1_act = apply_sim2real_obs_mask(o1_priv, sim2real_mask)

                    tm0_g = tm0_pin.to(device, non_blocking=use_cuda)
                    tm1_g = tm1_pin.to(device, non_blocking=use_cuda)
                    if forbid_farm_p0:
                        tm0_g[:, 4] = False
                        tm0_g[:, 21] = False
                    if forbid_farm_p1:
                        tm1_g[:, 4] = False
                        tm1_g[:, 21] = False
                    if disable_reserve_p0:
                        tm0_g[:, 18:24] = False
                    if disable_reserve_p1:
                        tm1_g[:, 18:24] = False
                    if wait1_only_p0:
                        tm0_g[:, 1:3] = False
                    if wait1_only_p1:
                        tm1_g[:, 1:3] = False
                    pm0_g = pm0_pin.to(device, non_blocking=use_cuda)
                    pm1_g = pm1_pin.to(device, non_blocking=use_cuda)
                    mi_g = mids_pin.to(device, non_blocking=use_cuda)
                    aw0_bool = aw0_np > 0
                    aw1_bool = aw1_np > 0
                    aw0_g = aw0_pin.to(device, non_blocking=use_cuda) > 0
                    aw1_g = aw1_pin.to(device, non_blocking=use_cuda) > 0

                    if env_place_mode == "oracle_ptr":
                        pb0_g = pb0_pin.to(device, non_blocking=use_cuda)
                        pb1_g = pb1_pin.to(device, non_blocking=use_cuda)
                    else:
                        cb0_g = pb0_pin.to(device, non_blocking=use_cuda)
                        cb1_g = pb1_pin.to(device, non_blocking=use_cuda)
                        if arch0 == "oracle_ptr":
                            pb0_g, has0 = _compute_live_oracle_bits_from_obs(
                                o0_priv, mi_g, cand_feats_g, cand_xy_g, cb0_g, bit_masks_64
                            )
                            tm0_g[:, 3:6] = tm0_g[:, 3:6] & has0
                        else:
                            pb0_g = cb0_g
                        if arch1 == "oracle_ptr":
                            pb1_g, has1 = _compute_live_oracle_bits_from_obs(
                                o1_priv, mi_g, cand_feats_g, cand_xy_g, cb1_g, bit_masks_64
                            )
                            tm1_g[:, 3:6] = tm1_g[:, 3:6] & has1
                        else:
                            pb1_g = cb1_g

                    out0 = _call_act_v5_batch_with_map_summaries(
                        act_v5_batch, map_summaries=map_summaries_g,
                        model=model_p0, env=env, player_idx=0, env_indices_np=None,
                        obs_actor_gpu=o0_act, obs_priv_gpu=None,
                        tmask_gpu=tm0_g, pmask_gpu=pm0_g, place_bits_gpu=pb0_g, map_ids_gpu=mi_g,
                        awake_mask_gpu=aw0_g, awake_mask_cpu=aw0_bool, h=h0, hc=None,
                        bit_masks_64=bit_masks_64, bit_masks_24=bit_masks_24, bit_masks_16=bit_masks_16,
                        oracle_static_keys=ok0, oracle_cand_xy=cand_xy_g, static_map_grid=sg0,
                        z_gpu=z0_gpu,
                        greedy=greedy, compute_logp=False, amp_dtype=amp_dtype,
                    )
                    out1 = _call_act_v5_batch_with_map_summaries(
                        act_v5_batch, map_summaries=map_summaries_g,
                        model=model_p1, env=env, player_idx=1, env_indices_np=None,
                        obs_actor_gpu=o1_act, obs_priv_gpu=None,
                        tmask_gpu=tm1_g, pmask_gpu=pm1_g, place_bits_gpu=pb1_g, map_ids_gpu=mi_g,
                        awake_mask_gpu=aw1_g, awake_mask_cpu=aw1_bool, h=h1, hc=None,
                        bit_masks_64=bit_masks_64, bit_masks_24=bit_masks_24, bit_masks_16=bit_masks_16,
                        oracle_static_keys=ok1, oracle_cand_xy=cand_xy_g, static_map_grid=sg1,
                        z_gpu=z1_gpu,
                        greedy=greedy, compute_logp=False, amp_dtype=amp_dtype,
                    )
                    h0 = out0["h"]
                    h1 = out1["h"]

                    at0, a10, a20 = out0["at_np"], out0["arg1_np"], out0["arg2_np"]
                    at1, a11, a21 = out1["at_np"], out1["arg1_np"], out1["arg2_np"]
                    if mixed_arch:
                        if arch0 == "oracle_ptr":
                            a10, a20 = _oracle_actions_to_resunet_coords(at0, a10, a20, mids_np, cand_xy_np)
                        if arch1 == "oracle_ptr":
                            a11, a21 = _oracle_actions_to_resunet_coords(at1, a11, a21, mids_np, cand_xy_np)

                env.step_v5_into_bf16(
                    at0, a10, a20,
                    at1, a11, a21,
                    obs0_np, tm0_np, pm0_np,
                    rew_np, done_np, rnd_np, win_np, aw0_np, dt0_np,
                    place_mode=env_place_mode,
                    cand_bits_p0=cand0_np,
                    coarse_bits_p0=cb0_np,
                    obs_p1=obs1_np,
                    type_mask_p1=tm1_np,
                    ptr_mask_p1=pm1_np,
                    cand_bits_p1=cand1_np,
                    coarse_bits_p1=cb1_np,
                    awake_p1=aw1_np,
                    dt_p1=dt1_np,
                    map_ids=mids_np,
                )

                done_mask = done_np > 0.5
                if cg_dual is not None:
                    rst_np[:] = done_mask
                if done_mask.any():
                    just_done = done_mask & (~finished)
                    if just_done.any():
                        for i in np.flatnonzero(just_done):
                            finished[i] = True
                            g_idx = batch_offset + int(i)
                            slot_rounds[g_idx] = int(rnd_np[i])
                            slot_filled[g_idx] = True
                            wc = int(win_np[i])
                            if wc > 0:
                                p0_wins += 1
                                slot_p0_scores[g_idx] = 1.0
                            elif wc < 0:
                                p1_wins += 1
                                slot_p0_scores[g_idx] = 0.0
                            else:
                                draws += 1
                                slot_p0_scores[g_idx] = 0.5
                    if cg_dual is None:
                        d_gpu = torch.from_numpy(done_mask).to(device)
                        h0[:, d_gpu, :] = 0.0
                        h1[:, d_gpu, :] = 0.0

                if finished.all():
                    break

            batch_offset += take
            remaining -= take

    if cg_dual is not None:
        del cg_dual

    rounds_list = slot_rounds[slot_filled].tolist()
    p0_scores_list = slot_p0_scores[slot_filled].tolist()
    return {
        "completed": p0_wins + draws + p1_wins,
        "p0_wins": p0_wins,
        "draws": draws,
        "p1_wins": p1_wins,
        "rounds": rounds_list,
        "p0_scores": p0_scores_list,
    }


def evaluate_v5_h2h_pair(
    model_a: Any,
    model_b: Any,
    data_dir: str,
    map_paths: List[str],
    n_games: int,
    batch_size: int,
    frame_skip: int,
    max_ticks: int,
    greedy: bool,
    sim2real_mask: Optional[Any],
    device: Any,
    amp_dtype: Any,
    z_a: str = "",
    z_b: str = "",
    forbid_farm_a: bool = False,
    forbid_farm_b: bool = False,
    forbid_subbrf_farm_p2_a: bool = False,
    forbid_subbrf_farm_p2_b: bool = False,
    disable_reserve_a: bool = False,
    disable_reserve_b: bool = False,
    wait1_only_a: bool = False,
    wait1_only_b: bool = False,
    seed: int = 0,
    use_cuda_graph: bool = True,
) -> Dict[str, Any]:
    n_ab = n_games // 2
    n_ba = n_games - n_ab
    # Identical base seed across Half 0 (A=P0) and Half 1 (A=P1) for exact paired-seed mirroring
    seed_ab = (int(seed) * 1000003 + 17) & 0xFFFFFFFFFFFFFFFF
    seed_ba = seed_ab
    ab = evaluate_v5_h2h_half(
        model_a, model_b, data_dir, map_paths, n_ab, batch_size, frame_skip, max_ticks,
        greedy, sim2real_mask, device, amp_dtype, z_p0=z_a, z_p1=z_b,
        forbid_farm_p0=forbid_farm_a, forbid_farm_p1=forbid_farm_b,
        forbid_subbrf_farm_p2_p0=forbid_subbrf_farm_p2_a, forbid_subbrf_farm_p2_p1=forbid_subbrf_farm_p2_b,
        disable_reserve_p0=disable_reserve_a, disable_reserve_p1=disable_reserve_b,
        wait1_only_p0=wait1_only_a, wait1_only_p1=wait1_only_b,
        seed=seed_ab,
        use_cuda_graph=use_cuda_graph,
    )
    ba = evaluate_v5_h2h_half(
        model_b, model_a, data_dir, map_paths, n_ba, batch_size, frame_skip, max_ticks,
        greedy, sim2real_mask, device, amp_dtype, z_p0=z_b, z_p1=z_a,
        forbid_farm_p0=forbid_farm_b, forbid_farm_p1=forbid_farm_a,
        forbid_subbrf_farm_p2_p0=forbid_subbrf_farm_p2_b, forbid_subbrf_farm_p2_p1=forbid_subbrf_farm_p2_a,
        disable_reserve_p0=disable_reserve_b, disable_reserve_p1=disable_reserve_a,
        wait1_only_p0=wait1_only_b, wait1_only_p1=wait1_only_a,
        seed=seed_ba,
        use_cuda_graph=use_cuda_graph,
    )
    a_wins = ab["p0_wins"] + ba["p1_wins"]
    b_wins = ab["p1_wins"] + ba["p0_wins"]
    draws = ab["draws"] + ba["draws"]
    completed = a_wins + b_wins + draws
    wr_a, lo_a, hi_a = wilson_ci(a_wins + 0.5 * draws, completed)
    a_p0_eff = ab["p0_wins"] + 0.5 * ab["draws"]
    a_p1_eff = ba["p1_wins"] + 0.5 * ba["draws"]
    wr_p0, _, _ = wilson_ci(a_p0_eff, ab["completed"])
    wr_p1, _, _ = wilson_ci(a_p1_eff, ba["completed"])
    seat_skew_pp = round(100.0 * (wr_p0 - wr_p1), 2)
    seat_skew_z = round(two_proportion_z(a_p0_eff, ab["completed"], a_p1_eff, ba["completed"]), 3)

    ab_scores = ab.get("p0_scores") or []
    ba_scores = ba.get("p0_scores") or []
    n_paired = min(len(ab_scores), len(ba_scores))
    if n_paired >= 2:
        a_p0_arr = np.asarray(ab_scores[:n_paired], dtype=np.float64)
        a_p1_arr = 1.0 - np.asarray(ba_scores[:n_paired], dtype=np.float64)
        pair_scores_arr = 0.5 * (a_p0_arr + a_p1_arr)
        rng_b = np.random.default_rng((int(seed) ^ 0x5A17) & 0xFFFFFFFF)
        idx_b = rng_b.integers(0, n_paired, size=(5000, n_paired))
        b_means = pair_scores_arr[idx_b].mean(axis=1)
        paired_lo = float(np.percentile(b_means, 2.5))
        paired_hi = float(np.percentile(b_means, 97.5))
        pair_scores_list = [round(float(x), 4) for x in pair_scores_arr.tolist()]
    elif n_paired == 1:
        ps0 = 0.5 * (float(ab_scores[0]) + (1.0 - float(ba_scores[0])))
        pair_scores_list = [round(ps0, 4)]
        paired_lo, paired_hi = lo_a, hi_a
    else:
        pair_scores_list = []
        paired_lo, paired_hi = lo_a, hi_a

    all_r = ab["rounds"] + ba["rounds"]
    r_arr = np.asarray(all_r, dtype=np.float64) if all_r else np.zeros(1, dtype=np.float64)
    return {
        "completed": int(completed),
        "a_wins": int(a_wins),
        "draws": int(draws),
        "b_wins": int(b_wins),
        "wr_pct": round(100.0 * wr_a, 3),
        "ci_lo_pct": round(100.0 * lo_a, 3),
        "ci_hi_pct": round(100.0 * hi_a, 3),
        "paired_ci_lo_pct": round(100.0 * paired_lo, 3),
        "paired_ci_hi_pct": round(100.0 * paired_hi, 3),
        "pair_scores": pair_scores_list,
        "a_as_p0_wr_pct": round(100.0 * wr_p0, 2),
        "a_as_p1_wr_pct": round(100.0 * wr_p1, 2),
        "seat_skew_pp": seat_skew_pp,
        "seat_skew_z": seat_skew_z,
        "ab_completed": int(ab["completed"]),
        "ab_p0_eff_wins": float(a_p0_eff),
        "ba_completed": int(ba["completed"]),
        "ba_p0_eff_wins": float(ba["p0_wins"] + 0.5 * ba["draws"]),
        "avg_round": round(float(np.mean(r_arr)) if completed > 0 else 0.0, 2),
        "r18_pct": round(100.0 * float(np.sum(r_arr >= 18.0)) / max(completed, 1), 2) if completed > 0 else 0.0,
        "r20_pct": round(100.0 * float(np.sum(r_arr >= 20.0)) / max(completed, 1), 2) if completed > 0 else 0.0,
        "r25_pct": round(100.0 * float(np.sum(r_arr >= 25.0)) / max(completed, 1), 2) if completed > 0 else 0.0,
    }


def _aggregate_v5_bot_results(per_bot: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    if not per_bot:
        return {}
    wins = sum(r["wins"] for r in per_bot.values())
    draws = sum(r["draws"] for r in per_bot.values())
    losses = sum(r["losses"] for r in per_bot.values())
    completed = wins + draws + losses
    pooled_wr, pooled_lo, pooled_hi = wilson_ci(wins + 0.5 * draws, completed)

    def _m(k: str) -> float:
        return float(np.mean([r[k] for r in per_bot.values()]))

    return {
        "seat": "P0",
        "completed": int(completed),
        "wins": int(wins),
        "draws": int(draws),
        "losses": int(losses),
        "macro_wr_pct": round(_m("wr_pct"), 3),
        "pooled_wr_pct": round(100.0 * pooled_wr, 3),
        "pooled_ci_lo_pct": round(100.0 * pooled_lo, 3),
        "pooled_ci_hi_pct": round(100.0 * pooled_hi, 3),
        "macro_avg_round": round(_m("avg_round"), 3),
        "macro_r18_pct": round(_m("r18_pct"), 2),
        "macro_r20_pct": round(_m("r20_pct"), 2),
        "macro_r25_pct": round(_m("r25_pct"), 2),
        "macro_pct_games_with_farm": round(_m("pct_games_with_farm"), 2),
        "macro_avg_max_farms": round(_m("avg_max_farms"), 3),
        "macro_avg_upg_farm_p1": round(_m("upg_farm_p1"), 3),
        "macro_avg_max_20": round(_m("net_max_20"), 3),
        "macro_avg_dart_places": round(_m("avg_dart_places"), 3),
        "macro_avg_ace_places": round(_m("avg_ace_places"), 3),
        "macro_avg_sends": round(_m("avg_sends"), 3),
        "macro_avg_boosts": round(_m("avg_boosts"), 3),
        "macro_avg_reserves": round(_m("avg_reserves"), 3),
        "macro_avg_set_target": round(_m("avg_set_target"), 3),
        "macro_avg_set_ace": round(_m("avg_set_ace"), 3),
        "macro_wait1_pct": round(_m("wait1_pct"), 2),
        "macro_wait4_pct": round(_m("wait4_pct"), 2),
        "macro_wait12_pct": round(_m("wait12_pct"), 2),
    }


def render_v5_markdown(report: Dict[str, Any]) -> str:
    env_meta = report["env"]
    cfg = report["config"]
    lines: List[str] = []
    lines.append("# V5 Semi-MDP Policy Evaluation Scoreboard")
    lines.append("")
    lines.append(
        f"- **Timestamp (UTC):** `{report['timestamp_utc']}` | **Elapsed:** `{report['elapsed_s']:.1f}s`"
    )
    lines.append(
        f"- **Sim Provenance:** `sim_hash={env_meta['sim_hash'][:16]}...` | "
        f"`SIM_PHYSICS_VERSION={env_meta['sim_physics_version']}` | "
        f"`V5_OBS_DIM={env_meta['v5_obs_dim']}` | `V5_NUM_TYPES={env_meta['v5_num_types']}`"
    )
    lines.append(
        f"- **Eval Config:** `games={cfg['games']}` | `frame_skip={cfg['frame_skip']}` | "
        f"`max_ticks={cfg['max_ticks']}` | `greedy={cfg['greedy']}` | `sim2real={cfg['sim2real']}` | "
        f"`maps={','.join(cfg['map_paths'])}`"
    )
    lines.append("")

    for entry in report["checkpoints"]:
        meta = entry["meta"]
        bots = entry.get("bots", {})
        agg = entry.get("aggregate", {})
        lines.append(
            f"## Checkpoint: `{meta['label']}` (`{meta['spatial_arch']}`, upd={meta['update']}, tag=`{meta['tag']}`, obs={meta['obs_dim']}, seat=`P0`)"
        )
        lines.append("")
        if not bots:
            lines.append("_Bot suite skipped (`--skip-bots`)._")
            lines.append("")
            continue
        lines.append(
            "| Opponent (neural seat=P0) | N (W-D-L) | WR% [95% Boot CI] | Avg R | R18+% | R20+% | MaxF | UpgFP1 | Max20+ | W(1/4/12)% | Res | Tgt | AceM | Dart/Ace | Sends | Boosts |"
        )
        lines.append(
            "| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | :---: | ---: | ---: |"
        )
        for bname, r in bots.items():
            ci_str = f"**{r['wr_pct']:5.1f}%** [{r.get('paired_ci_lo_pct', r['ci_lo_pct']):4.1f}%, {r.get('paired_ci_hi_pct', r['ci_hi_pct']):4.1f}%]"
            wdl_str = f"{r['completed']} ({r['wins']}-{r['draws']}-{r['losses']})"
            w_str = f"{r['wait1_pct']:.0f}/{r['wait4_pct']:.0f}/{r['wait12_pct']:.0f}"
            da_str = f"{r['avg_dart_places']:.1f}/{r['avg_ace_places']:.1f}"
            lines.append(
                f"| {bname} | {wdl_str} | {ci_str} | {r['avg_round']:.1f} | "
                f"{r['r18_pct']:.1f}% | {r.get('r20_pct', 0.0):.1f}% | "
                f"{r['avg_max_farms']:.2f} | {r.get('upg_farm_p1', 0.0):.2f} | {r.get('net_max_20', 0.0):.2f} | "
                f"{w_str} | {r['avg_reserves']:.1f} | "
                f"{r['avg_set_target']:.1f} | {r['avg_set_ace']:.1f} | {da_str} | "
                f"{r['avg_sends']:.1f} | {r['avg_boosts']:.2f} |"
            )
        if agg:
            ci_str = f"**{agg['pooled_wr_pct']:5.1f}%** [{agg['pooled_ci_lo_pct']:4.1f}%, {agg['pooled_ci_hi_pct']:4.1f}%]"
            wdl_str = f"{agg['completed']} ({agg['wins']}-{agg['draws']}-{agg['losses']})"
            w_str = f"{agg['macro_wait1_pct']:.0f}/{agg['macro_wait4_pct']:.0f}/{agg['macro_wait12_pct']:.0f}"
            da_str = f"{agg['macro_avg_dart_places']:.1f}/{agg['macro_avg_ace_places']:.1f}"
            lines.append(
                f"| **ALL (Macro {agg['macro_wr_pct']:.1f}%)** | {wdl_str} | {ci_str} | "
                f"{agg['macro_avg_round']:.1f} | {agg['macro_r18_pct']:.1f}% | {agg.get('macro_r20_pct', 0.0):.1f}% | "
                f"{agg['macro_avg_max_farms']:.2f} | {agg.get('macro_avg_upg_farm_p1', 0.0):.2f} | {agg.get('macro_avg_max_20', 0.0):.2f} | "
                f"{w_str} | {agg['macro_avg_reserves']:.1f} | {agg['macro_avg_set_target']:.1f} | {agg['macro_avg_set_ace']:.1f} | "
                f"{da_str} | {agg['macro_avg_sends']:.1f} | {agg['macro_avg_boosts']:.2f} |"
            )
        lines.append("")

    ckpts = report["checkpoints"]
    if len(ckpts) >= 2 and all(c.get("bots") for c in ckpts):
        bot_names = list(ckpts[0]["bots"].keys())
        lines.append("## Multi-Checkpoint Comparison (seat=P0, WR% [95% Wilson CI])")
        lines.append("")
        hdr = "| Checkpoint (`arch`, upd) | Pooled WR% | " + " | ".join(bot_names) + " |"
        sep = "| :--- | :---: | " + " | ".join([":---:"] * len(bot_names)) + " |"
        lines.append(hdr)
        lines.append(sep)
        for entry in ckpts:
            m = entry["meta"]
            agg = entry["aggregate"]
            row = [
                f"`{m['label']}` (`{m['spatial_arch']}`, {m['update']})",
                f"**{agg['pooled_wr_pct']:.1f}%** [{agg['pooled_ci_lo_pct']:.1f}-{agg['pooled_ci_hi_pct']:.1f}]",
            ]
            for bn in bot_names:
                r = entry["bots"][bn]
                row.append(f"{r['wr_pct']:.1f}% [{r['ci_lo_pct']:.1f}-{r['ci_hi_pct']:.1f}]")
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")

    h2h = report.get("h2h")
    if h2h and h2h.get("matrix"):
        labels = [c["meta"]["label"] for c in ckpts]
        mat = h2h["matrix"]
        lines.append(f"## Mirror-Balanced H2H Payoff Matrix (`N={h2h['games_per_pair']}` games/pair, row vs col)")
        lines.append("")
        lines.append("| Row \\ Col | " + " | ".join(f"`{lb}`" for lb in labels) + " |")
        lines.append("| :--- | " + " | ".join([":---:"] * len(labels)) + " |")
        for i, row_lb in enumerate(labels):
            cells = []
            for j, col_lb in enumerate(labels):
                if i == j:
                    cells.append("—")
                else:
                    c = mat[row_lb][col_lb]
                    cells.append(f"**{c['wr_pct']:.1f}%** [{c['ci_lo_pct']:.1f}-{c['ci_hi_pct']:.1f}]")
            lines.append(f"| `{row_lb}` | " + " | ".join(cells) + " |")
        lines.append("")

        sk = h2h.get("seat_skew")
        if sk:
            lines.append(
                f"- **Aggregate Seat Skew (P0 vs P1):** P0 WR=`{sk['p0_wr_pct']:.2f}%`, "
                f"P1 WR=`{sk['p1_wr_pct']:.2f}%`, skew=`{sk['skew_pp']:+.2f}pp` (`z={sk['z']:+.2f}`, N=`{sk['total_games']}`)"
            )
            lines.append("")

        nash = h2h.get("nash")
        if nash and nash.get("weights"):
            gv_ci = nash.get("bootstrap_ci", {}).get("game_value_ci95", [0.0, 0.0])
            lines.append(
                f"### Exact Zero-Sum Maximin Nash Equilibrium (`solver={nash['solver']}`, "
                f"`game_val={nash['game_value']:+.4f}` [{gv_ci[0]:+.4f}, {gv_ci[1]:+.4f}], `max_expl={nash['max_exploitability']:.6f}`)"
            )
            lines.append("")
            lines.append("| Strategy | Nash Weight% [95% Boot CI] | Expected WR% vs Nash |")
            lines.append("| :--- | :---: | ---: |")
            w_map = nash["weights"]
            ci_map = nash.get("bootstrap_ci", {}).get("weights_ci95", {})
            ev_map = nash.get("expected_wr_vs_nash_pct", {})
            for lb in labels:
                wp = 100.0 * float(w_map.get(lb, 0.0))
                wlo, whi = ci_map.get(lb, [0.0, 0.0])
                ev = float(ev_map.get(lb, 50.0))
                lines.append(f"| `{lb}` | **{wp:5.1f}%** [{100.0*wlo:4.1f}%, {100.0*whi:4.1f}%] | {ev:5.1f}% |")
            lines.append("")

    return "\n".join(lines)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="High-Precision V5 Policy Scoreboard with Wilson 95% CIs, V5 telemetry, and cross-arch H2H matrix."
    )
    p.add_argument("--ckpt", action="append", default=[], help="Checkpoint path (repeatable; supports path:z syntax)")
    p.add_argument("--ckpts", nargs="+", default=[], help="One or more checkpoint paths (supports path:z syntax, e.g. main.pt:farm main.pt:rush)")
    p.add_argument("--strategy-z", type=str, default="", choices=("", "uncond", "rush", "farm", "macro", "zero"), help="Default strategy latent z if not specified per-ckpt via path:z")
    p.add_argument("--games", type=int, default=400, help="Games per bot per checkpoint (default: 400)")
    p.add_argument("--batch-size", type=int, default=256, help="Concurrent VecOffsideEnv batch size (default: 256)")
    p.add_argument("--bots", type=str, default=",".join(DEFAULT_BOT_POOL))
    p.add_argument("--include-dfa-ref", action="store_true", help="Include native Rust DfaReferenceBot (mode=26 / bot=22) in bot suite")
    p.add_argument("--dfa-ref-only", action="store_true", help="Evaluate strictly against native Rust DfaReferenceBot (mode=26 / bot=22)")
    p.add_argument("--h2h", action="store_true", help="Run mirror-balanced pairwise H2H payoff matrix")
    p.add_argument("--h2h-games", type=int, default=0, help="Games per H2H pair (default: --games)")
    p.add_argument("--skip-bots", action="store_true", help="Skip scripted bot suite")
    p.add_argument("--frame-skip", type=int, default=6)
    p.add_argument("--max-ticks", type=int, default=20000)
    p.add_argument("--greedy", action="store_true")
    p.add_argument("--data-dir", type=str, default="data")
    p.add_argument("--map-path", type=str, default="data/maps/offside.toml")
    p.add_argument(
        "--sim2real",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Mask privileged opponent obs (default: True; pass --no-sim2real to disable)",
    )
    p.add_argument("--allow-hash-mismatch", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="auto", choices=("auto", "cuda", "cpu"))
    p.add_argument(
        "--no-cuda-graph",
        action="store_false",
        dest="use_cuda_graph",
        default=True,
        help="Disable static CUDA Graph inference (fall back to eager PyTorch for parity debugging).",
    )
    p.add_argument("--out-json", type=str, default="")
    p.add_argument("--out-md", type=str, default="")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    ckpt_paths_raw = list(args.ckpt) + list(args.ckpts)
    if not ckpt_paths_raw:
        raise SystemExit("Error: provide at least one checkpoint via --ckpt or --ckpts.")

    ckpt_specs: List[Tuple[Path, str]] = []
    for raw in ckpt_paths_raw:
        p, z_role = parse_ckpt_z_spec(raw, default_z=args.strategy_z)
        if not p.exists():
            raise SystemExit(f"Error: checkpoint not found: {p}")
        ckpt_specs.append((p, z_role))

    if args.dfa_ref_only:
        bots = [("DfaReferenceBot", 26)]
    else:
        bots = [] if args.skip_bots else resolve_bots(args.bots)
        if args.include_dfa_ref and all(lbl != "DfaReferenceBot" for lbl, _ in bots):
            bots.append(("DfaReferenceBot", 26))
    map_paths = [m.strip() for m in args.map_path.split(",") if m.strip()]

    import torch
    import btdb_env
    from rl.train_v5 import build_sim2real_obs_mask

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if (args.device != "cpu" and torch.cuda.is_available()) else "cpu")
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    v5_obs_dim = int(btdb_env.V5_OBS_DIM)
    sim_phys_ver = str(getattr(btdb_env, "SIM_PHYSICS_VERSION", "unknown"))
    sim_hash_val = str(btdb_env.sim_hash(args.data_dir, map_paths))
    if not args.sim2real:
        print(
            "[WARN] --no-sim2real enabled (privileged observations) — results are NOT sim2real-realistic!",
            file=sys.stderr,
            flush=True,
        )
    sim2real_mask = build_sim2real_obs_mask(v5_obs_dim, device, amp_dtype) if args.sim2real else None

    t0 = time.perf_counter()
    models: List[Any] = []
    metas: List[Dict[str, Any]] = []
    loaded_cache: Dict[str, Tuple[Any, Dict[str, Any]]] = {}
    for p, z_role in ckpt_specs:
        key = str(p.resolve())
        if key in loaded_cache:
            base_m, base_meta = loaded_cache[key]
            m = base_m
            meta = dict(base_meta)
            if z_role:
                meta["strategy_z"] = z_role
                meta["label"] = f"{p.stem}:{z_role}"
        else:
            m, meta = _load_v5_for_eval(
                p, device, amp_dtype, strategy_z=z_role,
                expected_sim_hash=sim_hash_val,
                allow_hash_mismatch=bool(args.allow_hash_mismatch),
            )
            loaded_cache[key] = (m, meta)
        models.append(m)
        metas.append(meta)
    _dedupe_labels(metas)

    ckpt_reports: List[Dict[str, Any]] = []
    for idx, (model, meta) in enumerate(zip(models, metas)):
        per_bot: Dict[str, Dict[str, Any]] = {}
        if bots:
            print(
                f"[V5-EVAL {idx + 1}/{len(models)}] {meta['label']} ({meta['spatial_arch']}, upd={meta['update']}) "
                f"across {len(bots)} bots x {args.games} games...",
                file=sys.stderr,
                flush=True,
            )
            for bname, bmode in bots:
                res = evaluate_v5_vs_bot(
                    model=model,
                    data_dir=args.data_dir,
                    map_paths=map_paths,
                    bot_mode=bmode,
                    n_games=args.games,
                    batch_size=args.batch_size,
                    frame_skip=args.frame_skip,
                    max_ticks=args.max_ticks,
                    greedy=args.greedy,
                    sim2real_mask=sim2real_mask,
                    device=device,
                    amp_dtype=amp_dtype,
                    strategy_z=meta.get("strategy_z", ""),
                    forbid_farm=bool(meta.get("forbid_farm", False)),
                    forbid_subbrf_farm_p2=bool(meta.get("forbid_subbrf_farm_p2", False)),
                    disable_reserve=bool(meta.get("disable_reserve", False)),
                    wait1_only=bool(meta.get("wait1_only", False)),
                    seed=int(args.seed) + idx * 1009,
                    use_cuda_graph=bool(args.use_cuda_graph),
                )
                per_bot[bname] = res
                print(
                    f"  -> {bname:15s}: {res['wins']}-{res['draws']}-{res['losses']} | "
                    f"{res['wr_pct']:5.1f}% [{res['paired_ci_lo_pct']:4.1f}%, {res['paired_ci_hi_pct']:4.1f}%] "
                    f"| AvgR={res['avg_round']:.1f} R18+={res['r18_pct']:.1f}% R20+={res['r20_pct']:.1f}% "
                    f"| MaxF={res['avg_max_farms']:.2f} UpgFP1={res['upg_farm_p1']:.2f} Max20+={res['net_max_20']:.2f} "
                    f"| W={res['wait1_pct']:.0f}/{res['wait4_pct']:.0f}/{res['wait12_pct']:.0f}% "
                    f"| Res={res['avg_reserves']:.1f} Tgt={res['avg_set_target']:.1f} AceM={res['avg_set_ace']:.1f}",
                    file=sys.stderr,
                    flush=True,
                )
        ckpt_reports.append(
            {
                "meta": meta,
                "bots": per_bot,
                "aggregate": _aggregate_v5_bot_results(per_bot),
            }
        )

    h2h_section: Optional[Dict[str, Any]] = None
    if args.h2h and len(models) >= 2:
        h2h_games = args.h2h_games if args.h2h_games > 0 else args.games
        labels = [m["label"] for m in metas]
        matrix: Dict[str, Dict[str, Any]] = {lb: {} for lb in labels}
        pairs_summary: List[Dict[str, Any]] = []
        print(
            f"[V5-H2H] Running mirror-balanced matrix ({len(models)} ckpts, {h2h_games} games/pair)...",
            file=sys.stderr,
            flush=True,
        )
        for i in range(len(models)):
            for j in range(i + 1, len(models)):
                res_ij = evaluate_v5_h2h_pair(
                    models[i], models[j], args.data_dir, map_paths, h2h_games,
                    args.batch_size, args.frame_skip, args.max_ticks,
                    args.greedy, sim2real_mask, device, amp_dtype,
                    z_a=metas[i].get("strategy_z", ""),
                    z_b=metas[j].get("strategy_z", ""),
                    forbid_farm_a=bool(metas[i].get("forbid_farm", False)),
                    forbid_farm_b=bool(metas[j].get("forbid_farm", False)),
                    forbid_subbrf_farm_p2_a=bool(metas[i].get("forbid_subbrf_farm_p2", False)),
                    forbid_subbrf_farm_p2_b=bool(metas[j].get("forbid_subbrf_farm_p2", False)),
                    disable_reserve_a=bool(metas[i].get("disable_reserve", False)),
                    disable_reserve_b=bool(metas[j].get("disable_reserve", False)),
                    wait1_only_a=bool(metas[i].get("wait1_only", False)),
                    wait1_only_b=bool(metas[j].get("wait1_only", False)),
                    seed=int(args.seed) + i * 1009 + j * 37,
                    use_cuda_graph=bool(args.use_cuda_graph),
                )
                wr_ji, lo_ji, hi_ji = wilson_ci(res_ij["b_wins"] + 0.5 * res_ij["draws"], res_ij["completed"])
                j_p0_wr = round(100.0 - res_ij["a_as_p1_wr_pct"], 2)
                j_p1_wr = round(100.0 - res_ij["a_as_p0_wr_pct"], 2)
                res_ji = {
                    "completed": res_ij["completed"],
                    "a_wins": res_ij["b_wins"],
                    "draws": res_ij["draws"],
                    "b_wins": res_ij["a_wins"],
                    "wr_pct": round(100.0 * wr_ji, 3),
                    "ci_lo_pct": round(100.0 * lo_ji, 3),
                    "ci_hi_pct": round(100.0 * hi_ji, 3),
                    "paired_ci_lo_pct": round(100.0 - res_ij["paired_ci_hi_pct"], 3),
                    "paired_ci_hi_pct": round(100.0 - res_ij["paired_ci_lo_pct"], 3),
                    "pair_scores": [round(1.0 - float(x), 4) for x in res_ij.get("pair_scores", [])],
                    "a_as_p0_wr_pct": j_p0_wr,
                    "a_as_p1_wr_pct": j_p1_wr,
                    "seat_skew_pp": round(j_p0_wr - j_p1_wr, 2),
                    "seat_skew_z": res_ij["seat_skew_z"],
                    "avg_round": res_ij["avg_round"],
                    "r18_pct": res_ij["r18_pct"],
                    "r20_pct": res_ij["r20_pct"],
                    "r25_pct": res_ij["r25_pct"],
                }
                matrix[labels[i]][labels[j]] = res_ij
                matrix[labels[j]][labels[i]] = res_ji
                pairs_summary.append({"a": labels[i], "b": labels[j], **res_ij})
                print(
                    f"  -> {labels[i]} ({metas[i]['spatial_arch']}) vs {labels[j]} ({metas[j]['spatial_arch']}): "
                    f"{res_ij['wr_pct']:5.1f}% [{res_ij['ci_lo_pct']:4.1f}%, {res_ij['ci_hi_pct']:4.1f}%] "
                    f"(P0={res_ij['a_as_p0_wr_pct']:.1f}%, P1={res_ij['a_as_p1_wr_pct']:.1f}%, "
                    f"skew={res_ij['seat_skew_pp']:+.1f}pp z={res_ij['seat_skew_z']:+.2f})",
                    file=sys.stderr,
                    flush=True,
                )
        tot_games = sum(int(p["ab_completed"]) + int(p["ba_completed"]) for p in pairs_summary)
        tot_p0_eff = sum(float(p["ab_p0_eff_wins"]) + float(p["ba_p0_eff_wins"]) for p in pairs_summary)
        p0_agg_wr = 100.0 * tot_p0_eff / max(tot_games, 1)
        agg_z = (tot_p0_eff - 0.5 * tot_games) / (0.5 * math.sqrt(tot_games)) if tot_games > 0 else 0.0
        seat_skew_agg = {
            "total_games": int(tot_games),
            "p0_wr_pct": round(p0_agg_wr, 3),
            "p1_wr_pct": round(100.0 - p0_agg_wr, 3),
            "skew_pp": round(2.0 * (p0_agg_wr - 50.0), 3),
            "z": round(float(agg_z), 3),
        }
        # Compute Exact Zero-Sum Maximin Nash Equilibrium over antisymmetric payoff matrix A
        M = len(models)
        A_mat = np.zeros((M, M), dtype=np.float64)
        for i in range(M):
            for j in range(M):
                if i != j:
                    A_mat[i, j] = (float(matrix[labels[i]][labels[j]]["wr_pct"]) - 50.0) / 50.0
        nash_w, nash_val, nash_expl, nash_solver = solve_zero_sum_nash(A_mat)
        exp_payoff_vs_nash = A_mat @ nash_w
        boot_ci = bootstrap_nash_ci(matrix, labels, n_boot=1000, seed=int(args.seed))
        nash_summary = {
            "solver": nash_solver,
            "game_value": round(float(nash_val), 6),
            "max_exploitability": round(float(nash_expl), 6),
            "weights": {lb: round(float(w), 6) for lb, w in zip(labels, nash_w.tolist())},
            "expected_wr_vs_nash_pct": {
                lb: round(50.0 + 50.0 * float(ev), 3) for lb, ev in zip(labels, exp_payoff_vs_nash.tolist())
            },
            "bootstrap_ci": boot_ci,
        }
        print(
            f"[V5-NASH] ({nash_solver}, expl={nash_expl:.6f}): "
            + ", ".join(f"{lb}={100.0*w:.1f}%" for lb, w in zip(labels, nash_w.tolist())),
            file=sys.stderr,
            flush=True,
        )
        h2h_section = {
            "games_per_pair": int(h2h_games),
            "matrix": matrix,
            "pairs": pairs_summary,
            "seat_skew": seat_skew_agg,
            "nash": nash_summary,
        }

    elapsed = time.perf_counter() - t0
    report: Dict[str, Any] = {
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_s": round(elapsed, 2),
        "env": {
            "sim_hash": sim_hash_val,
            "sim_physics_version": sim_phys_ver,
            "v5_obs_dim": v5_obs_dim,
            "v5_num_types": int(btdb_env.V5_NUM_TYPES),
            "device": str(device),
            "dtype": str(amp_dtype),
        },
        "config": {
            "games": int(args.games),
            "batch_size": int(args.batch_size),
            "bots": [b[0] for b in bots],
            "frame_skip": int(args.frame_skip),
            "max_ticks": int(args.max_ticks),
            "greedy": bool(args.greedy),
            "sim2real": bool(args.sim2real),
            "seed": int(args.seed),
            "data_dir": args.data_dir,
            "map_paths": map_paths,
            "h2h": bool(args.h2h),
        },
        "checkpoints": ckpt_reports,
        "h2h": h2h_section,
    }

    md = render_v5_markdown(report)
    print(md)

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[SAVED] JSON -> {out_p}", file=sys.stderr)

    if args.out_md:
        out_m = Path(args.out_md)
        out_m.parent.mkdir(parents=True, exist_ok=True)
        out_m.write_text(md, encoding="utf-8")
        print(f"[SAVED] Markdown -> {out_m}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
