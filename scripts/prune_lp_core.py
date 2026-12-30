#!/usr/bin/env python3
"""
Efficiency Pass Item #2 — Lossless Active LP Core Pruning Utility (`scripts/prune_lp_core.py`).

Reads a full V5 payoff matrix JSON (e.g. `logs/offside_farm_s18/payoff_20x20_lp.json`)
and optional `payoff_cache.json`, identifies a compact, strictly lossless active LP core
(e.g. 14 agents out of 20 for Stage 19, 14 agents out of 20 for Stage 18, 14 agents out of
20 for Stage 17, 14 agents out of 20 for Stage 16, 14 out of 20 for Stage 15, 14 out of
20 for Stage 14, 14 out of 24 for Stage 13, 17 out of 25 for Stage 12, 19 out of 28 for
Stage 11, or 20 out of 42 for Stage 8), verifies exact LP equivalence (<= 1e-6 pp /
0.000000 pp delta) across ALL minimax LP variants + Symmetric Nash:
  1. All-Main Exact LP (`all_main_lp`)
  2. All-Mains >=75%-Farm Exact LP (`all_mains_ge75_farm_lp`)
  3. Canonical [75-85%]F Deploy LP (`canonical_deploy_75_85_lp`, when present in metadata)
  4. Canonical [80-85%]F Deploy LP (`canonical_deploy_80_85_lp`, when present in metadata)
  5. Canonical [75-80%]F Deploy LP (`canonical_deploy_75_80_lp`, when canonical defender present)
  6. All-Mains >=65%-Farm Exact LP (`all_mains_ge65_farm_lp`)
  7. Vetted/Canonical >=65%-Farm Exact LP (`vetted_ge65_farm_lp`)
  8. 100% Farm-Only Exact LP — All Farming Mains (`farming_only_all_lp`)
  9. 100% Farm-Only Exact LP — Vetted/Canonical Farming Mains (`farming_only_vetted_lp`)
 10. Symmetric Zero-Sum Nash LP (`symmetric_nash`)

Iteratively auto-restores any pruned agent that carries primal or dual support in ANY of the
active minimax LP variants (or Symmetric Nash), or shifts ANY LP variant / full-pool attacker
leakage by > `--tol-pp`, verifies `payoff_cache.json` coverage & `forbid_subbrf_farm_p2 == False`
metadata for every kept checkpoint, and emits a self-contained manifest JSON.

Strictly CPU-only (pure NumPy / Python; CPU-only `torch.load` for checkpoint metadata check).
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from rl.nash_psro import (
    PayoffMatrixCache,
    _simplex_min_lp,
    sha256_file,
    solve_basin_floored_deploy_minimax,
    solve_restricted_minimax_deploy,
    solve_symmetric_nash,
)

# Default Stage-8 Active LP Core seed categories (20 agents out of 42)
DEFAULT_KEEP_FARMING_MAINS: Tuple[str, ...] = (
    "farm_s7_flagship",
    "farm_s7_fortress",
    "farm_s7_wB",
    "farm_s6_aggro_macro",
    "farm_s6_anti_rush",
    "farm_s6_wB",
    "farm_s5_jugg_def",
    "farm_s5_aggro_tempo",
)

DEFAULT_KEEP_ANCHOR_MAINS: Tuple[str, ...] = (
    "r17_s3_tempo_jugg",
    "r17_s1_gen",
    "r16_s6_counter_b",
    "r17_s2_jugg_def",
    "r17_s4_jugg_macro",
)

DEFAULT_KEEP_EXPLOITERS: Tuple[str, ...] = (
    "exp_farm7_self",
    "exp_farm7_cross",
    "exp_farm6_self",
    "exp_farm6_cross",
    "exp_farm5_self",
    "exp_farm5_cross",
    "exp_r17a_self",
)

# Default Stage-11 Active LP Core seed categories (19 agents out of 28)
STAGE11_KEEP_FARMING_MAINS: Tuple[str, ...] = (
    "farm_s10_flagship",
    "farm_s10_aggro_punisher",
    "farm_s10_wB",
    "farm_s8_flagship",
    "farm_s8_jugg_tempo",
    "farm_s8_wB",
    "farm_s7_wB",
    "farm_s5_jugg_def",
)

STAGE11_KEEP_ANCHOR_MAINS: Tuple[str, ...] = (
    "offside_s10_defender",
    "r17_s1_gen",
    "r16_s6_counter_b",
)

STAGE11_KEEP_EXPLOITERS: Tuple[str, ...] = (
    "exp_farm10_self",
    "exp_farm10_cross",
    "exp_farm9_self",
    "exp_farm9_cross",
    "exp_farm8_self",
    "exp_farm8_cross",
    "exp_farm7_self",
    "exp_farm7_cross",
)

# Default Stage-12 Active LP Core seed categories (17 agents out of 25)
STAGE12_KEEP_FARMING_MAINS: Tuple[str, ...] = (
    "farm_s11_flagship",
    "farm_s11_aggro_tempo",
    "farm_s11_wB",
    "farm_s10_wB",
    "farm_s5_jugg_def",
)

STAGE12_KEEP_ANCHOR_MAINS: Tuple[str, ...] = (
    "offside_s11_jugg_defender",
    "offside_s10_defender",
    "r17_s1_gen",
    "r16_s6_counter_b",
)

STAGE12_KEEP_EXPLOITERS: Tuple[str, ...] = (
    "exp_farm11_self",
    "exp_farm11_cross",
    "exp_farm10_self",
    "exp_farm10_cross",
    "exp_farm9_self",
    "exp_farm8_cross",
    "exp_farm7_self",
    "exp_farm7_cross",
)

# Default Stage-13 Active LP Core seed categories (14 agents out of 24)
STAGE13_KEEP_FARMING_MAINS: Tuple[str, ...] = (
    "farm_s12_flagship",
    "farm_s12_jugg_counter",
    "farm_s12_wB",
    "farm_s11_wB",
    "farm_s5_jugg_def",
)

STAGE13_KEEP_ANCHOR_MAINS: Tuple[str, ...] = (
    "offside_s12_rush_defender",
    "offside_s12_jugg_defender",
    "r16_s6_counter_b",
)

STAGE13_KEEP_EXPLOITERS: Tuple[str, ...] = (
    "exp_farm12_self",
    "exp_farm12_cross",
    "exp_farm11_self",
    "exp_farm11_cross",
    "exp_farm10_cross",
    "exp_farm9_self",
)

# Default Stage-14 Active LP Core seed categories (14 agents out of 20)
STAGE14_KEEP_FARMING_MAINS: Tuple[str, ...] = (
    "farm_s13_flagship",
    "farm_s13_moab_counter",
    "farm_s13_wB",
    "farm_s11_wB",
    "farm_s5_jugg_def",
)

STAGE14_KEEP_ANCHOR_MAINS: Tuple[str, ...] = (
    "offside_s12_rush_defender",
    "offside_s12_jugg_defender",
    "offside_s13_jugg_defender",
    "r16_s6_counter_b",
)

STAGE14_KEEP_EXPLOITERS: Tuple[str, ...] = (
    "exp_farm13_self",
    "exp_farm13_cross",
    "exp_farm12_self",
    "exp_farm12_cross",
    "exp_farm11_cross",
)

# Default Stage-15 Active LP Core seed categories (14 agents out of 20)
STAGE15_KEEP_FARMING_MAINS: Tuple[str, ...] = (
    "farm_s14_flagship",
    "farm_s14_counter",
    "farm_s14_wB",
    "farm_s13_wB",
    "farm_s13_flagship",
)

STAGE15_KEEP_ANCHOR_MAINS: Tuple[str, ...] = (
    "offside_s14_jugg_defender",
    "offside_s12_jugg_defender",
    "r16_s6_counter_b",
    "offside_s12_rush_defender",
)

STAGE15_KEEP_EXPLOITERS: Tuple[str, ...] = (
    "exp_farm14_self",
    "exp_farm14_cross",
    "exp_farm13_self",
    "exp_farm13_cross",
    "exp_farm12_cross",
)

# Default Stage-16 Active LP Core seed categories (14 agents out of 20)
STAGE16_KEEP_FARMING_MAINS: Tuple[str, ...] = (
    "farm_s15_wB",
    "farm_s15_flagship",
    "farm_s15_counter",
    "farm_s14_wB",
    "farm_s14_flagship",
    "farm_s13_flagship",
    "farm_s13_wB",
)

STAGE16_KEEP_ANCHOR_MAINS: Tuple[str, ...] = (
    "offside_s15_rush_defender",
    "offside_s14_jugg_defender",
    "offside_s12_rush_defender",
)

STAGE16_KEEP_EXPLOITERS: Tuple[str, ...] = (
    "exp_farm15_self",
    "exp_farm15_cross",
    "exp_farm14_self",
    "exp_farm14_cross",
)

# Default Stage-17 Active LP Core seed categories (14 agents out of 20)
STAGE17_KEEP_FARMING_MAINS: Tuple[str, ...] = (
    "farm_s16_wB",
    "farm_s16_flagship",
    "farm_s16_counter",
    "farm_s15_wB",
    "farm_s14_wB",
    "farm_s14_flagship",
    "farm_s13_flagship",
)

STAGE17_KEEP_ANCHOR_MAINS: Tuple[str, ...] = (
    "offside_s16_rush_defender",
    "offside_s14_jugg_defender",
    "offside_s12_rush_defender",
)

STAGE17_KEEP_EXPLOITERS: Tuple[str, ...] = (
    "exp_farm16_self",
    "exp_farm16_cross",
    "exp_farm15_self",
    "exp_farm15_cross",
)

# Default Stage-18 Active LP Core seed categories (14 agents out of 20)
STAGE18_KEEP_FARMING_MAINS: Tuple[str, ...] = (
    "farm_s17_wB",
    "farm_s17_counter",
    "farm_s17_flagship",
    "farm_s16_wB",
    "farm_s16_flagship",
    "farm_s15_wB",
    "farm_s14_flagship",
)

STAGE18_KEEP_ANCHOR_MAINS: Tuple[str, ...] = (
    "offside_s17_jugg_defender",
    "offside_s16_rush_defender",
    "offside_s14_jugg_defender",
)

STAGE18_KEEP_EXPLOITERS: Tuple[str, ...] = (
    "exp_farm17_self",
    "exp_farm17_cross",
    "exp_farm16_self",
    "exp_farm16_cross",
)

# Default Stage-19 Active LP Core seed categories (14 agents out of 20)
STAGE19_KEEP_FARMING_MAINS: Tuple[str, ...] = (
    "farm_s18_wB",
    "farm_s18_counter",
    "farm_s18_flagship",
    "farm_s17_wB",
    "farm_s17_counter",
    "farm_s16_wB",
    "farm_s16_flagship",
)

STAGE19_KEEP_ANCHOR_MAINS: Tuple[str, ...] = (
    "offside_s18_rush_defender",
    "offside_s17_jugg_defender",
    "offside_s14_jugg_defender",
)

STAGE19_KEEP_EXPLOITERS: Tuple[str, ...] = (
    "exp_farm18_self",
    "exp_farm18_cross",
    "exp_farm17_self",
    "exp_farm17_cross",
)

STAGE_PRESETS: Dict[int, Tuple[Tuple[str, ...], Tuple[str, ...], Tuple[str, ...]]] = {
    8: (DEFAULT_KEEP_FARMING_MAINS, DEFAULT_KEEP_ANCHOR_MAINS, DEFAULT_KEEP_EXPLOITERS),
    11: (STAGE11_KEEP_FARMING_MAINS, STAGE11_KEEP_ANCHOR_MAINS, STAGE11_KEEP_EXPLOITERS),
    12: (STAGE12_KEEP_FARMING_MAINS, STAGE12_KEEP_ANCHOR_MAINS, STAGE12_KEEP_EXPLOITERS),
    13: (STAGE13_KEEP_FARMING_MAINS, STAGE13_KEEP_ANCHOR_MAINS, STAGE13_KEEP_EXPLOITERS),
    14: (STAGE14_KEEP_FARMING_MAINS, STAGE14_KEEP_ANCHOR_MAINS, STAGE14_KEEP_EXPLOITERS),
    15: (STAGE15_KEEP_FARMING_MAINS, STAGE15_KEEP_ANCHOR_MAINS, STAGE15_KEEP_EXPLOITERS),
    16: (STAGE16_KEEP_FARMING_MAINS, STAGE16_KEEP_ANCHOR_MAINS, STAGE16_KEEP_EXPLOITERS),
    17: (STAGE17_KEEP_FARMING_MAINS, STAGE17_KEEP_ANCHOR_MAINS, STAGE17_KEEP_EXPLOITERS),
    18: (STAGE18_KEEP_FARMING_MAINS, STAGE18_KEEP_ANCHOR_MAINS, STAGE18_KEEP_EXPLOITERS),
    19: (STAGE19_KEEP_FARMING_MAINS, STAGE19_KEEP_ANCHOR_MAINS, STAGE19_KEEP_EXPLOITERS),
}

MINIMAX_LP_VARIANTS: Tuple[str, ...] = (
    "all_main_lp",
    "all_mains_ge75_farm_lp",
    "canonical_deploy_75_85_lp",
    "canonical_deploy_80_85_lp",
    "canonical_deploy_75_80_lp",
    "all_mains_ge65_farm_lp",
    "vetted_ge65_farm_lp",
    "farming_only_all_lp",
    "farming_only_vetted_lp",
)


def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _is_farming_main(name: str, role: str) -> bool:
    return str(role) == "main" and str(name).startswith("farm_")


def load_payoff_data(payoff_json: Path) -> Dict[str, Any]:
    """Loads names, roles, paths, vetted pool, metadata, and exact N x N matrix from payoff JSON."""
    raw = json.loads(payoff_json.read_text(encoding="utf-8"))
    meta = raw.get("meta", {})
    ckpts = raw.get("checkpoints", [])
    names: List[str] = [str(c["meta"]["label"]) for c in ckpts]
    n = len(names)
    if n == 0:
        raise ValueError(f"No checkpoints found in {payoff_json}")

    roles_map: Dict[str, str] = {str(k): str(v) for k, v in meta.get("roles", {}).items()}
    paths_map: Dict[str, str] = {str(k): str(v) for k, v in meta.get("paths", {}).items()}
    for c in ckpts:
        cm = c.get("meta", {})
        lbl = str(cm["label"])
        if lbl not in paths_map and "path" in cm:
            paths_map[lbl] = str(cm["path"])
        if lbl not in roles_map:
            roles_map[lbl] = "exploiter" if lbl.startswith("exp_") else "main"

    vetted_pool_source = "vetted_pool"
    canon_pool_raw = meta.get("farming_only_canonical_lp", {}).get("canonical_farm_pool", [])
    if canon_pool_raw:
        vetted_pool: Set[str] = {str(x) for x in canon_pool_raw if str(x) in names}
        vetted_pool_source = "canonical_farm_pool"
    else:
        vetted_pool = {
            str(x) for x in meta.get("vetted_farming_only_lp", {}).get("vetted_pool", []) if str(x) in names
        }
    if not vetted_pool:
        vetted_pool_source = "fallback_prefix"
        vetted_pool = {
            nm
            for nm in names
            if _is_farming_main(nm, roles_map[nm])
            and nm.startswith(
                (
                    "farm_s6_",
                    "farm_s7_",
                    "farm_s8_",
                    "farm_s10_",
                    "farm_s11_",
                    "farm_s12_",
                    "farm_s13_",
                    "farm_s14_",
                    "farm_s15_",
                    "farm_s16_",
                    "farm_s17_",
                    "farm_s18_",
                )
            )
        }

    # Detect canonical defender(s) per Canonical Deploy LP variant from metadata
    canonical_defenders_by_variant: Dict[str, List[str]] = {}
    canonical_defender: Optional[str] = None
    for cd_key in ("canonical_deploy_75_85_lp", "canonical_deploy_80_85_lp", "canonical_deploy_75_80_lp"):
        cd_meta = meta.get(cd_key) or {}
        defs: List[str] = []
        if isinstance(cd_meta, Mapping):
            for nm in cd_meta.get("weights_pct", {}).keys():
                s_nm = str(nm)
                if s_nm in names and not s_nm.startswith("farm_") and roles_map.get(s_nm) == "main":
                    if s_nm not in defs:
                        defs.append(s_nm)
        if defs:
            canonical_defenders_by_variant[cd_key] = defs
            if canonical_defender is None:
                canonical_defender = defs[0]
    if canonical_defender is None and "offside_s10_defender" in names:
        canonical_defender = "offside_s10_defender"
    has_canonical_deploy_75_85 = bool(meta.get("canonical_deploy_75_85_lp"))
    has_canonical_deploy_80_85 = bool(meta.get("canonical_deploy_80_85_lp"))

    mat_dict = raw["h2h"]["matrix"]
    M = np.full((n, n), 0.5, dtype=np.float64)
    missing_cells = 0
    for i, a in enumerate(names):
        row_a = mat_dict.get(a, {})
        for j, b in enumerate(names):
            if i == j:
                M[i, j] = 0.5
                continue
            cell = row_a.get(b)
            if cell is None:
                missing_cells += 1
                continue
            M[i, j] = float(cell["wr_pct"]) / 100.0
    if missing_cells > 0:
        raise ValueError(f"Payoff matrix in {payoff_json} has {missing_cells} missing cells")

    # Symmetrize floating-point rounding cleanly
    M = np.clip(0.5 * (M + (1.0 - M.T)), 0.0, 1.0)
    np.fill_diagonal(M, 0.5)

    return {
        "raw": raw,
        "meta": meta,
        "names": names,
        "roles": roles_map,
        "paths": paths_map,
        "vetted_pool": vetted_pool,
        "vetted_pool_source": vetted_pool_source,
        "canonical_defender": canonical_defender,
        "canonical_defenders_by_variant": canonical_defenders_by_variant,
        "has_canonical_deploy_75_85": has_canonical_deploy_75_85,
        "has_canonical_deploy_80_85": has_canonical_deploy_80_85,
        "matrix": M,
        "sim_hash": str(meta.get("sim_hash") or raw.get("env", {}).get("sim_hash", "")),
        "mask_version": str(meta.get("mask_version") or raw.get("env", {}).get("mask_version", "")),
        "games_per_pair": int(meta.get("games_per_pair") or raw.get("h2h", {}).get("games_per_pair", 400)),
    }


def _solve_canonical_deploy_75_80_lp(
    M: np.ndarray,
    subset_indices: Sequence[int],
    farm_indices: Sequence[int],
    defender_idx: Union[int, Sequence[int]],
    names: Sequence[str],
    *,
    farm_floor: float = 0.75,
    farm_ceil: float = 0.80,
) -> Optional[Dict[str, Any]]:
    """
    Exact Canonical [farm_floor, farm_ceil]F Deploy LP (matching Stage 10-13 runners):
      - Eligible defenders: `subset_indices` = `farm_indices | defender_indices`
      - Defender(s) total weight in `[1 - farm_ceil, 1 - farm_floor]`
      - Farming share in `[farm_floor, farm_ceil]`
      - Minimizes worst-case attacker WR across ALL rows of `M`.
    """
    if isinstance(defender_idx, (int, np.integer)):
        def_set = {int(defender_idx)}
    else:
        def_set = {int(i) for i in defender_idx}
    S = sorted(set(int(i) for i in subset_indices))
    if not def_set or not any(d in S for d in def_set) or not any(int(i) in S for i in farm_indices):
        return None
    ns = len(S)
    na = int(M.shape[0])
    if len(def_set) == 1:
        only_d = next(iter(def_set))
        lb = np.array([0.0 if g != only_d else (1.0 - float(farm_ceil)) for g in S], dtype=np.float64)
        ub = np.array([1.0 if g != only_d else (1.0 - float(farm_floor)) for g in S], dtype=np.float64)
    else:
        lb = np.zeros((ns,), dtype=np.float64)
        ub = np.ones((ns,), dtype=np.float64)
    cap_q = np.maximum(ub - lb, 0.0)
    rem_sum = 1.0 - float(lb.sum())
    if rem_sum < -1e-9 or rem_sum > float(cap_q.sum()) + 1e-9:
        return None

    farm_set = set(int(i) for i in farm_indices)
    f_loc = [k for k, g in enumerate(S) if g in farm_set]
    lb_f = float(sum(lb[k] for k in f_loc))
    cap_f = float(sum(cap_q[k] for k in f_loc))

    q_f_lo = max(0.0, float(farm_floor) - lb_f)
    q_f_hi = float(farm_ceil) - lb_f
    if q_f_hi < -1e-9 or q_f_lo > cap_f + 1e-9 or q_f_lo > q_f_hi + 1e-9:
        return None
    use_f_lo = (0 < len(f_loc) < ns) and (q_f_lo > 1e-12)
    use_f_hi = (0 < len(f_loc) < ns) and (q_f_hi < min(rem_sum, cap_f) - 1e-12)

    M_AS = M[:, S].astype(np.float64)
    base_att = M_AS @ lb
    n_extra = int(use_f_lo) + int(use_f_hi)
    n_vars = ns + 1 + na + ns + n_extra
    n_rows = na + 1 + ns + n_extra

    c = np.zeros((n_vars,), dtype=np.float64)
    c[ns] = 1.0
    A_eq = np.zeros((n_rows, n_vars), dtype=np.float64)
    b_eq = np.zeros((n_rows,), dtype=np.float64)

    A_eq[:na, :ns] = -M_AS
    A_eq[:na, ns] = 1.0
    A_eq[:na, ns + 1 : ns + 1 + na] = -np.eye(na, dtype=np.float64)
    b_eq[:na] = 2.0 + base_att

    A_eq[na, :ns] = 1.0
    b_eq[na] = max(0.0, rem_sum)

    A_eq[na + 1 : na + 1 + ns, :ns] = np.eye(ns, dtype=np.float64)
    A_eq[na + 1 : na + 1 + ns, ns + 1 + na : ns + 1 + na + ns] = np.eye(ns, dtype=np.float64)
    b_eq[na + 1 : na + 1 + ns] = cap_q

    row_cur = na + 1 + ns
    var_cur = ns + 1 + na + ns
    if use_f_lo:
        for k in f_loc:
            A_eq[row_cur, k] = 1.0
        A_eq[row_cur, var_cur] = -1.0
        b_eq[row_cur] = q_f_lo
        row_cur += 1
        var_cur += 1
    if use_f_hi:
        for k in f_loc:
            A_eq[row_cur, k] = 1.0
        A_eq[row_cur, var_cur] = 1.0
        b_eq[row_cur] = max(0.0, q_f_hi)
        row_cur += 1
        var_cur += 1

    sol = _simplex_min_lp(c, A_eq, b_eq)
    if sol is None:
        return None

    q = np.clip(sol[:ns], 0.0, cap_q)
    p_sub = lb + q
    s_p = float(p_sub.sum())
    if s_p <= 1e-12:
        return None
    p_sub /= s_p
    f_share = float(sum(p_sub[k] for k in f_loc))
    if f_share < float(farm_floor) - 1e-5 or f_share > float(farm_ceil) + 1e-5:
        return None
    if np.any(p_sub > ub + 1e-5) or np.any(p_sub < lb - 1e-5):
        return None

    att_wrs = M_AS @ p_sub
    worst_idx = int(np.argmax(att_wrs))
    v_val = float(att_wrs[worst_idx])
    eff_sup = float(1.0 / np.sum(np.square(p_sub)))
    w_full = np.zeros((na,), dtype=np.float64)
    for k, g in enumerate(S):
        w_full[g] = float(p_sub[k])
    return {
        "minimax_attacker_wr": v_val,
        "minimax_attacker_wr_pct": round(100.0 * v_val, 4),
        "worst_attacker_idx": worst_idx,
        "worst_attacker_name": str(names[worst_idx]),
        "eff_support": eff_sup,
        "farm_share_pct": round(100.0 * f_share, 4),
        "defender_share_pct": round(100.0 * (1.0 - f_share), 4),
        "weights": w_full,
        "weights_by_name": {str(names[i]): float(w_full[i]) for i in range(na)},
        "attacker_wr_by_name": {str(names[i]): float(att_wrs[i]) for i in range(na)},
    }


def solve_all_lp_variants(
    M_full: np.ndarray,
    full_names: Sequence[str],
    sub_names: Sequence[str],
    roles: Mapping[str, str],
    vetted_pool: Set[str],
    canonical_defender: Optional[str] = None,
    include_canonical_80_85: bool = False,
    include_canonical_75_85: bool = False,
    canonical_defenders_by_variant: Optional[Mapping[str, Sequence[str]]] = None,
) -> Dict[str, Any]:
    """
    Solves ALL exact minimax deploy LP variants + Symmetric Zero-Sum Nash on `sub_names`:
      1. `all_main_lp`              : All Mains eligible vs all attackers in `sub_names`
      2. `all_mains_ge75_farm_lp`   : All Mains with FarmShare >= 75%
      3. `canonical_deploy_75_85_lp`: Canonical [75-85%]F (Vetted/Canon Farm + Canonical Defender(s); when enabled)
      4. `canonical_deploy_80_85_lp`: Canonical [80-85%]F (Vetted/Canon Farm + Canonical Defender(s); when enabled)
      5. `canonical_deploy_75_80_lp`: Canonical [75-80%]F (Vetted/Canon Farm + Canonical Defender(s))
      6. `all_mains_ge65_farm_lp`   : All Mains with FarmShare >= 65%
      7. `vetted_ge65_farm_lp`      : Vetted/Canon Farming + Non-Farming Mains with FarmShare >= 65%
      8. `farming_only_all_lp`      : 100% Farm-Only (All Farming Mains)
      9. `farming_only_vetted_lp`   : 100% Farm-Only (Vetted/Canon Farming Mains)
     10. `symmetric_nash`           : Exact symmetric zero-sum Nash over `sub_names`
    """
    name_to_full_idx = {nm: i for i, nm in enumerate(full_names)}
    sub_idx = [name_to_full_idx[nm] for nm in sub_names]
    Ms = M_full[np.ix_(sub_idx, sub_idx)]
    k = len(sub_names)
    all_att = list(range(k))

    elig_all_mains = [i for i, nm in enumerate(sub_names) if roles[nm] == "main"]
    elig_nonfarm_mains = [i for i, nm in enumerate(sub_names) if roles[nm] == "main" and not nm.startswith("farm_")]
    elig_farm_mains = [i for i, nm in enumerate(sub_names) if _is_farming_main(nm, roles[nm])]
    elig_vetted_farm = [i for i, nm in enumerate(sub_names) if nm in vetted_pool]
    elig_vetted_plus_nonfarm = sorted(set(elig_vetted_farm) | set(elig_nonfarm_mains))

    out: Dict[str, Any] = {}
    out["all_main_lp"] = (
        solve_restricted_minimax_deploy(Ms, eligible_indices=elig_all_mains, names=list(sub_names))
        if elig_all_mains
        else None
    )
    out["all_mains_ge75_farm_lp"] = (
        solve_basin_floored_deploy_minimax(
            Ms,
            eligible_indices=elig_all_mains,
            basin_groups={"farming": elig_farm_mains},
            min_basin_weight=0.75,
            hard_basins=["farming"],
            max_penalty_pp=100.0,
            attacker_indices=all_att,
            names=list(sub_names),
        )
        if (elig_all_mains and elig_farm_mains)
        else None
    )

    def _solve_canon_variant(var_key: str, f_lo: float, f_hi: float) -> Optional[Dict[str, Any]]:
        var_defs = (
            list(canonical_defenders_by_variant.get(var_key, ()))
            if canonical_defenders_by_variant is not None
            else []
        )
        if not var_defs and canonical_defender is not None:
            var_defs = [canonical_defender]
        if not var_defs or not elig_vetted_farm:
            return None
        def_sub_indices = [list(sub_names).index(d) for d in var_defs if d in sub_names]
        if not def_sub_indices:
            return None
        elig_canon_dep = sorted(set(elig_vetted_farm) | set(def_sub_indices))
        return _solve_canonical_deploy_75_80_lp(
            Ms,
            subset_indices=elig_canon_dep,
            farm_indices=elig_vetted_farm,
            defender_idx=def_sub_indices[0] if len(def_sub_indices) == 1 else def_sub_indices,
            names=list(sub_names),
            farm_floor=f_lo,
            farm_ceil=f_hi,
        )

    if canonical_defender is not None or canonical_defenders_by_variant:
        if include_canonical_75_85:
            out["canonical_deploy_75_85_lp"] = _solve_canon_variant("canonical_deploy_75_85_lp", 0.75, 0.85)
        if include_canonical_80_85:
            out["canonical_deploy_80_85_lp"] = _solve_canon_variant("canonical_deploy_80_85_lp", 0.80, 0.85)
        out["canonical_deploy_75_80_lp"] = _solve_canon_variant("canonical_deploy_75_80_lp", 0.75, 0.80)
    out["all_mains_ge65_farm_lp"] = (
        solve_basin_floored_deploy_minimax(
            Ms,
            eligible_indices=elig_all_mains,
            basin_groups={"farming": elig_farm_mains},
            min_basin_weight=0.65,
            hard_basins=["farming"],
            max_penalty_pp=100.0,
            attacker_indices=all_att,
            names=list(sub_names),
        )
        if (elig_all_mains and elig_farm_mains)
        else None
    )
    out["vetted_ge65_farm_lp"] = (
        solve_basin_floored_deploy_minimax(
            Ms,
            eligible_indices=elig_vetted_plus_nonfarm,
            basin_groups={"farming": elig_vetted_farm},
            min_basin_weight=0.65,
            hard_basins=["farming"],
            max_penalty_pp=100.0,
            attacker_indices=all_att,
            names=list(sub_names),
        )
        if elig_vetted_farm
        else None
    )
    out["farming_only_all_lp"] = (
        solve_restricted_minimax_deploy(Ms, eligible_indices=elig_farm_mains, names=list(sub_names))
        if elig_farm_mains
        else None
    )
    out["farming_only_vetted_lp"] = (
        solve_restricted_minimax_deploy(Ms, eligible_indices=elig_vetted_farm, names=list(sub_names))
        if elig_vetted_farm
        else None
    )
    out["symmetric_nash"] = solve_symmetric_nash(Ms, n_boot=0)
    return out


def _active_minimax_variants(full_sols: Mapping[str, Any]) -> List[str]:
    return [k for k in MINIMAX_LP_VARIANTS if full_sols.get(k) is not None]


def evaluate_core_vs_full(
    M_full: np.ndarray,
    full_names: Sequence[str],
    core_names: Sequence[str],
    full_sols: Mapping[str, Any],
    core_sols: Mapping[str, Any],
    tol_pp: float,
) -> Dict[str, Any]:
    """
    Compares every active LP variant solved on `core_names` against the full `N x N` reference:
      - `delta_pp` = `core_minimax_wr_pct - full_minimax_wr_pct`
      - `max_weight_delta_pp` = max absolute deploy weight difference over all `N` agents
      - `full_pool_leakage_pp` = max attacker WR over ALL `N` agents against `w_core` minus `full_minimax_wr_pct`
      - `missing_support_agents` = any pruned agent carrying primal or dual support in `full_sols[key]`
    """
    name_to_full_idx = {nm: i for i, nm in enumerate(full_names)}
    core_set = set(core_names)
    n = len(full_names)
    variants_report: Dict[str, Any] = {}
    max_abs_delta_pp = 0.0
    max_weight_delta_pp = 0.0
    max_leakage_pp = 0.0
    all_ok = True

    for key in _active_minimax_variants(full_sols):
        sf = full_sols[key]
        sc = core_sols.get(key)
        full_wr_pct = 100.0 * float(sf["minimax_attacker_wr"])
        wf = {str(k): float(v) for k, v in sf["weights_by_name"].items()}
        full_dw = {str(k): float(v) for k, v in sf.get("attacker_weights_by_name", {}).items()}
        missing_primal = [nm for nm, w in wf.items() if w > 1e-6 and nm not in core_set]
        missing_dual = [nm for nm, w in full_dw.items() if w > 1e-6 and nm not in core_set]
        missing_support = sorted(set(missing_primal) | set(missing_dual))

        if sc is None:
            all_ok = False
            max_abs_delta_pp = max(max_abs_delta_pp, 100.0)
            max_weight_delta_pp = max(max_weight_delta_pp, 100.0)
            max_leakage_pp = max(max_leakage_pp, 100.0)
            variants_report[key] = {
                "full_minimax_wr_pct": round(full_wr_pct, 4),
                "core_minimax_wr_pct": None,
                "delta_pp": 100.0,
                "max_weight_delta_pp": 100.0,
                "full_worst_attacker": str(sf["worst_attacker_name"]),
                "core_worst_attacker": None,
                "full_pool_worst_attacker_vs_core": str(sf["worst_attacker_name"]),
                "full_pool_worst_attacker_vs_core_pct": 100.0,
                "full_pool_leakage_pp": 100.0,
                "full_weights_pct": {k: round(100.0 * v, 4) for k, v in wf.items() if v > 1e-4},
                "core_weights_pct": {},
                "missing_support_agents": missing_support,
                "lossless_ok": False,
            }
            continue

        core_wr_pct = 100.0 * float(sc["minimax_attacker_wr"])
        delta_pp = core_wr_pct - full_wr_pct

        wc = {str(k): float(v) for k, v in sc["weights_by_name"].items()}
        w_diff_pp = 100.0 * max(abs(wf.get(nm, 0.0) - wc.get(nm, 0.0)) for nm in full_names)

        # Evaluate core's deploy mixture against ALL N attackers in M_full!
        w_vec_full = np.zeros((n,), dtype=np.float64)
        for nm, wt in wc.items():
            w_vec_full[name_to_full_idx[nm]] = wt
        # M_full[a, d] is attacker a's WR vs defender d
        att_wrs_vs_core = M_full @ w_vec_full
        worst_full_idx = int(np.argmax(att_wrs_vs_core))
        worst_full_wr_pct = 100.0 * float(att_wrs_vs_core[worst_full_idx])
        leakage_pp = worst_full_wr_pct - full_wr_pct

        ok = (abs(delta_pp) <= tol_pp) and (abs(leakage_pp) <= tol_pp) and (len(missing_support) == 0)
        all_ok = all_ok and ok
        max_abs_delta_pp = max(max_abs_delta_pp, abs(delta_pp))
        max_weight_delta_pp = max(max_weight_delta_pp, w_diff_pp)
        max_leakage_pp = max(max_leakage_pp, max(0.0, leakage_pp))

        variants_report[key] = {
            "full_minimax_wr_pct": round(full_wr_pct, 4),
            "core_minimax_wr_pct": round(core_wr_pct, 4),
            "delta_pp": round(delta_pp, 6),
            "max_weight_delta_pp": round(w_diff_pp, 6),
            "full_worst_attacker": str(sf["worst_attacker_name"]),
            "core_worst_attacker": str(sc["worst_attacker_name"]),
            "full_pool_worst_attacker_vs_core": str(full_names[worst_full_idx]),
            "full_pool_worst_attacker_vs_core_pct": round(worst_full_wr_pct, 4),
            "full_pool_leakage_pp": round(leakage_pp, 6),
            "full_weights_pct": {k: round(100.0 * v, 4) for k, v in wf.items() if v > 1e-4},
            "core_weights_pct": {k: round(100.0 * v, 4) for k, v in wc.items() if v > 1e-4},
            "missing_support_agents": missing_support,
            "lossless_ok": ok,
        }

    # Bonus: Symmetric Zero-Sum Nash verification
    nf = full_sols["symmetric_nash"]
    nc = core_sols["symmetric_nash"]
    nf_w = {nm: float(w) for nm, w in zip(full_names, nf.weights.tolist())}
    nc_w = {nm: float(w) for nm, w in zip(core_names, nc.weights.tolist())}
    nash_missing = [nm for nm, w in nf_w.items() if w > 1e-6 and nm not in core_set]
    nash_w_diff_pp = 100.0 * max(abs(nf_w.get(nm, 0.0) - nc_w.get(nm, 0.0)) for nm in full_names)
    w_nash_full = np.array([nc_w.get(nm, 0.0) for nm in full_names], dtype=np.float64)
    nash_expl_vs_full_pp = 100.0 * max(0.0, float(np.max(M_full @ w_nash_full) - 0.5))
    nash_ok = (nash_expl_vs_full_pp <= tol_pp) and (len(nash_missing) == 0)
    all_ok = all_ok and nash_ok
    variants_report["symmetric_nash"] = {
        "full_exploitability_pp": round(100.0 * float(nf.exploitability), 6),
        "core_exploitability_pp": round(100.0 * float(nc.exploitability), 6),
        "core_exploitability_vs_full_pool_pp": round(nash_expl_vs_full_pp, 6),
        "max_weight_delta_pp": round(nash_w_diff_pp, 6),
        "full_weights_pct": {k: round(100.0 * v, 4) for k, v in nf_w.items() if v > 1e-4},
        "core_weights_pct": {k: round(100.0 * v, 4) for k, v in nc_w.items() if v > 1e-4},
        "missing_support_agents": nash_missing,
        "lossless_ok": nash_ok,
    }

    return {
        "all_ok": all_ok,
        "max_abs_delta_pp": max_abs_delta_pp,
        "max_weight_delta_pp": max_weight_delta_pp,
        "max_leakage_pp": max_leakage_pp,
        "variants": variants_report,
    }


def prune_to_lossless_core(
    data: Mapping[str, Any],
    seed_keep_names: Sequence[str],
    tol_pp: float = 1e-6,
    canonical_defender: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Starts from `seed_keep_names` and iteratively restores any pruned agent needed
    to achieve exact losslessness (`<= tol_pp` across ALL 7 minimax LP variants,
    full-pool attacker leakage, Symmetric Nash, and zero missing primal/dual support).
    """
    full_names: List[str] = list(data["names"])
    roles: Dict[str, str] = dict(data["roles"])
    vetted_pool: Set[str] = set(data["vetted_pool"])
    canon_def: Optional[str] = canonical_defender if canonical_defender is not None else data.get("canonical_defender")
    canon_defs_by_var: Optional[Dict[str, List[str]]] = (
        None if canonical_defender is not None else dict(data.get("canonical_defenders_by_variant") or {})
    )
    include_canon_75_85: bool = bool(data.get("has_canonical_deploy_75_85", False))
    include_canon_80_85: bool = bool(data.get("has_canonical_deploy_80_85", False))
    M_full: np.ndarray = data["matrix"]

    full_set = set(full_names)
    unknown = [nm for nm in seed_keep_names if nm not in full_set]
    if unknown:
        raise ValueError(f"Requested seed keep agents not in payoff matrix: {unknown}")

    full_sols = solve_all_lp_variants(
        M_full,
        full_names,
        full_names,
        roles,
        vetted_pool,
        canonical_defender=canon_def,
        include_canonical_80_85=include_canon_80_85,
        include_canonical_75_85=include_canon_75_85,
        canonical_defenders_by_variant=canon_defs_by_var,
    )
    active_variants = _active_minimax_variants(full_sols)

    kept_set: Set[str] = set(seed_keep_names)
    restored: List[Dict[str, Any]] = []

    while True:
        # Preserve original ordering from full_names for deterministic matrices
        core_names = [nm for nm in full_names if nm in kept_set]
        core_sols = solve_all_lp_variants(
            M_full,
            full_names,
            core_names,
            roles,
            vetted_pool,
            canonical_defender=canon_def,
            include_canonical_80_85=include_canon_80_85,
            include_canonical_75_85=include_canon_75_85,
            canonical_defenders_by_variant=canon_defs_by_var,
        )
        cmp_res = evaluate_core_vs_full(M_full, full_names, core_names, full_sols, core_sols, tol_pp)

        if cmp_res["all_ok"]:
            return {
                "core_names": core_names,
                "pruned_names": [nm for nm in full_names if nm not in kept_set],
                "restored": restored,
                "full_sols": full_sols,
                "core_sols": core_sols,
                "comparison": cmp_res,
            }

        # Find highest-impact pruned agent to restore
        pruned_candidates = [nm for nm in full_names if nm not in kept_set]
        if not pruned_candidates:
            raise RuntimeError("Exhausted all agents without meeting lossless LP tolerance!")

        chosen: Optional[str] = None
        chosen_reason: str = ""

        # Priority 1: Any pruned agent with positive primal or dual support in ANY failing LP
        # or worst full-pool attacker violating core_sols!
        for key in active_variants:
            vr = cmp_res["variants"][key]
            if vr["lossless_ok"]:
                continue
            # Check missing primal support from full LP first (also repairs infeasible subsets)
            full_w = full_sols[key]["weights_by_name"]
            missing_primal = [(float(w), nm) for nm, w in full_w.items() if float(w) > 1e-6 and nm not in kept_set]
            if missing_primal:
                missing_primal.sort(reverse=True)
                chosen = missing_primal[0][1]
                chosen_reason = f"primal_support({key}: w={100.0 * missing_primal[0][0]:.2f}%)"
                break
            # Check worst full-pool attacker leakage
            worst_att = vr["full_pool_worst_attacker_vs_core"]
            if vr["full_pool_leakage_pp"] > tol_pp and worst_att not in kept_set:
                chosen = worst_att
                chosen_reason = f"attacker_leakage({key}: +{vr['full_pool_leakage_pp']:.4f}pp)"
                break
            # Check missing dual attacker support from full LP
            full_dw = full_sols[key].get("attacker_weights_by_name", {})
            missing_dual = [(float(w), nm) for nm, w in full_dw.items() if float(w) > 1e-6 and nm not in kept_set]
            if missing_dual:
                missing_dual.sort(reverse=True)
                chosen = missing_dual[0][1]
                chosen_reason = f"dual_support({key}: w={100.0 * missing_dual[0][0]:.2f}%)"
                break
            # Check binding attacker support (for constrained LPs without explicit dual vector)
            full_awr = full_sols[key].get("attacker_wr_by_name", {})
            v_star = float(full_sols[key]["minimax_attacker_wr"])
            missing_binding = [
                (float(w), nm)
                for nm, w in full_awr.items()
                if float(w) >= v_star - 1e-6 and nm not in kept_set
            ]
            if missing_binding:
                missing_binding.sort(reverse=True)
                chosen = missing_binding[0][1]
                chosen_reason = f"binding_attacker({key}: wr={100.0 * missing_binding[0][0]:.2f}%)"
                break

        # Priority 2: Symmetric Nash missing support / worst exploiters
        if chosen is None and not cmp_res["variants"]["symmetric_nash"]["lossless_ok"]:
            nf = full_sols["symmetric_nash"]
            missing_nash = [
                (float(w), nm)
                for nm, w in zip(full_names, nf.weights.tolist())
                if float(w) > 1e-6 and nm not in kept_set
            ]
            if missing_nash:
                missing_nash.sort(reverse=True)
                chosen = missing_nash[0][1]
                chosen_reason = f"symmetric_nash_support(w={100.0 * missing_nash[0][0]:.2f}%)"

        # Priority 3: Greedy exact scan over pruned candidates minimizing worst error
        if chosen is None:
            best_score = float("inf")
            for cand in pruned_candidates:
                trial_set = kept_set | {cand}
                trial_names = [nm for nm in full_names if nm in trial_set]
                trial_sols = solve_all_lp_variants(
                    M_full,
                    full_names,
                    trial_names,
                    roles,
                    vetted_pool,
                    canonical_defender=canon_def,
                    include_canonical_80_85=include_canon_80_85,
                    include_canonical_75_85=include_canon_75_85,
                    canonical_defenders_by_variant=canon_defs_by_var,
                )
                trial_cmp = evaluate_core_vs_full(M_full, full_names, trial_names, full_sols, trial_sols, tol_pp)
                score = max(trial_cmp["max_abs_delta_pp"], trial_cmp["max_leakage_pp"])
                if score < best_score - 1e-12:
                    best_score = score
                    chosen = cand
                    chosen_reason = f"greedy_lp_error_reduction(err={score:.6f}pp)"

        assert chosen is not None
        kept_set.add(chosen)
        restored.append({"name": chosen, "reason": chosen_reason})


def compute_h2h_pair_savings(
    n_full: int,
    n_core: int,
    games_per_pair: int = 400,
    new_agents_per_stage: int = 5,
) -> Dict[str, Any]:
    """Computes exact H2H pair & game savings for adding 1..new_agents_per_stage new agents."""
    full_pairs = n_full * (n_full - 1) // 2
    core_pairs = n_core * (n_core - 1) // 2
    saved_per_new_1 = n_full - n_core

    by_k: Dict[str, Any] = {}
    for k in range(1, max(1, int(new_agents_per_stage)) + 1):
        # Adding k new agents sequentially: sum_{i=0}^{k-1} (N + i) = k*N + k*(k-1)/2
        p_full = k * n_full + k * (k - 1) // 2
        p_core = k * n_core + k * (k - 1) // 2
        p_saved = p_full - p_core
        by_k[str(k)] = {
            "new_agents": k,
            "full_new_pairs": p_full,
            "core_new_pairs": p_core,
            "pairs_saved": p_saved,
            "pairs_saved_pct": round(100.0 * p_saved / max(p_full, 1), 2),
            "games_saved": p_saved * int(games_per_pair),
        }

    stage_k = by_k[str(max(1, int(new_agents_per_stage)))]
    return {
        "full_existing_pairs": full_pairs,
        "core_existing_pairs": core_pairs,
        "existing_pairs_pruned": full_pairs - core_pairs,
        "pairs_saved_per_new_agent": saved_per_new_1,
        "pairs_saved_per_new_agent_pct": round(100.0 * saved_per_new_1 / max(n_full, 1), 2),
        "games_saved_per_new_agent": saved_per_new_1 * int(games_per_pair),
        "default_stage_new_agents": int(new_agents_per_stage),
        "default_stage_full_new_pairs": stage_k["full_new_pairs"],
        "default_stage_core_new_pairs": stage_k["core_new_pairs"],
        "default_stage_pairs_saved": stage_k["pairs_saved"],
        "default_stage_pairs_saved_pct": stage_k["pairs_saved_pct"],
        "default_stage_games_saved": stage_k["games_saved"],
        "by_new_agent_count": by_k,
    }


def _verify_cache_coverage(
    cache_path: Optional[Path],
    names: Sequence[str],
    core_names: Sequence[str],
    paths: Mapping[str, str],
    sim_hash: str,
    mask_version: str,
    games_per_pair: int,
    seed_start: int = 110001,
    seed_end: int = 110200,
) -> Dict[str, Any]:
    shas: Dict[str, str] = {}
    missing_files: List[str] = []
    for nm in names:
        p = Path(paths[nm])
        if p.exists():
            shas[nm] = sha256_file(p)
        else:
            missing_files.append(nm)

    if cache_path is None or not cache_path.exists():
        return {
            "cache_checked": False,
            "cache_path": str(cache_path) if cache_path else "",
            "shas": shas,
            "missing_ckpt_files": missing_files,
            "cache_missing_pairs_core": None,
            "cache_missing_pairs_full": None,
        }

    cache = PayoffMatrixCache(cache_path)
    core_shas = [shas[nm] for nm in core_names if nm in shas]
    full_shas = [shas[nm] for nm in names if nm in shas]
    miss_core = (
        len(cache.missing_pairs(core_shas, sim_hash, mask_version, games_per_pair, seed_start, seed_end))
        if len(core_shas) == len(core_names)
        else -1
    )
    miss_full = (
        len(cache.missing_pairs(full_shas, sim_hash, mask_version, games_per_pair, seed_start, seed_end))
        if len(full_shas) == len(names)
        else -1
    )
    return {
        "cache_checked": True,
        "cache_path": str(cache_path),
        "cache_entries": len(cache.entries),
        "shas": shas,
        "missing_ckpt_files": missing_files,
        "cache_missing_pairs_core": miss_core,
        "cache_missing_pairs_full": miss_full,
        "cache_verified": (miss_core == 0 and len(missing_files) == 0),
    }


def _categorize_kept(
    name: str,
    role: str,
    farming_seed: Set[str],
    anchor_seed: Set[str],
    exp_seed: Set[str],
    restored_names: Set[str],
    force_keep_names: Optional[Set[str]] = None,
) -> str:
    if name in restored_names:
        return "restored_for_lossless_lp"
    if name in farming_seed:
        return "recent_vetted_or_top_farming_main"
    if name in anchor_seed:
        return "orthogonal_0farm_anchor_main"
    if name in exp_seed:
        return "active_top_exploiter"
    if force_keep_names and name in force_keep_names:
        return "force_kept"
    return "farming_main" if _is_farming_main(name, role) else role


def _inspect_kept_checkpoints_cpu(
    core_names: Sequence[str],
    paths: Mapping[str, str],
) -> Dict[str, Any]:
    """CPU-only verification that every kept checkpoint exists on disk and has `forbid_subbrf_farm_p2 == False`."""
    try:
        import torch
    except Exception:
        torch = None

    exists_map: Dict[str, bool] = {}
    forbid_map: Dict[str, Optional[bool]] = {}
    missing_core: List[str] = []
    masked_core: List[str] = []

    for nm in core_names:
        p = Path(paths[nm])
        ex = p.exists()
        exists_map[nm] = ex
        if not ex:
            missing_core.append(nm)
            forbid_map[nm] = None
            continue
        if torch is not None:
            ck = torch.load(str(p), map_location="cpu", weights_only=False)
            is_forbid = bool(ck.get("forbid_subbrf_farm_p2", False))
            forbid_map[nm] = is_forbid
            if is_forbid:
                masked_core.append(nm)
        else:
            forbid_map[nm] = None

    all_checked = all(forbid_map[nm] is not None for nm in core_names)
    return {
        "exists_map": exists_map,
        "forbid_subbrf_farm_p2_map": forbid_map,
        "missing_kept_files": missing_core,
        "masked_kept_agents": masked_core,
        "all_kept_exist_on_disk": len(missing_core) == 0,
        "all_kept_unmasked": (len(missing_core) == 0 and all_checked and len(masked_core) == 0),
    }


def build_active_lp_core_manifest(
    payoff_json: Path,
    *,
    payoff_cache: Optional[Path] = None,
    keep_farming_mains: Optional[Sequence[str]] = None,
    keep_anchor_mains: Optional[Sequence[str]] = None,
    keep_exploiters: Optional[Sequence[str]] = None,
    force_keep: Optional[Sequence[str]] = None,
    target_stage: Optional[int] = None,
    canonical_defender: Optional[str] = None,
    require_unmasked: bool = False,
    tol_pp: float = 1e-6,
    new_agents_per_stage: int = 5,
    seed_start: int = 110001,
    seed_end: int = 110200,
) -> Dict[str, Any]:
    data = load_payoff_data(payoff_json)
    full_names = data["names"]
    roles = data["roles"]
    paths = data["paths"]
    vetted_pool = data["vetted_pool"]
    meta = data["meta"]
    canon_def = canonical_defender if canonical_defender is not None else data.get("canonical_defender")

    if target_stage is not None:
        if int(target_stage) not in STAGE_PRESETS:
            raise ValueError(f"Unsupported --target-stage {target_stage}; supported: {sorted(STAGE_PRESETS)}")
        preset_farm, preset_anchor, preset_exp = STAGE_PRESETS[int(target_stage)]
    else:
        is_s18_plus = any(nm.startswith("farm_s18_") for nm in full_names)
        is_s17_plus = any(nm.startswith("farm_s17_") for nm in full_names)
        is_s16_plus = any(nm.startswith("farm_s16_") for nm in full_names)
        is_s15_plus = any(nm.startswith("farm_s15_") for nm in full_names)
        is_s14_plus = any(nm.startswith("farm_s14_") for nm in full_names)
        is_s13_plus = any(nm.startswith("farm_s13_") for nm in full_names)
        is_s12_plus = any(nm.startswith("farm_s12_") for nm in full_names)
        is_s11_plus = any(nm.startswith("farm_s11_") for nm in full_names)
        is_s10_plus = any(nm.startswith("farm_s10_") for nm in full_names)
        if is_s18_plus:
            preset_farm, preset_anchor, preset_exp = STAGE_PRESETS[19]
        elif is_s17_plus:
            preset_farm, preset_anchor, preset_exp = STAGE_PRESETS[18]
        elif is_s16_plus:
            preset_farm, preset_anchor, preset_exp = STAGE_PRESETS[17]
        elif is_s15_plus:
            preset_farm, preset_anchor, preset_exp = STAGE_PRESETS[16]
        elif is_s14_plus:
            preset_farm, preset_anchor, preset_exp = STAGE_PRESETS[15]
        elif is_s13_plus:
            preset_farm, preset_anchor, preset_exp = STAGE_PRESETS[14]
        elif is_s12_plus:
            preset_farm, preset_anchor, preset_exp = STAGE_PRESETS[13]
        elif is_s11_plus:
            preset_farm, preset_anchor, preset_exp = STAGE_PRESETS[12]
        elif is_s10_plus:
            preset_farm, preset_anchor, preset_exp = STAGE_PRESETS[11]
        else:
            preset_farm, preset_anchor, preset_exp = STAGE_PRESETS[8]

    if keep_farming_mains is None:
        keep_farming_mains = preset_farm
    if keep_anchor_mains is None:
        keep_anchor_mains = preset_anchor
    if keep_exploiters is None:
        keep_exploiters = preset_exp

    full_set = set(full_names)
    farming_keep = [nm for nm in keep_farming_mains if nm in full_set]
    anchor_keep = [nm for nm in keep_anchor_mains if nm in full_set]
    exp_keep = [nm for nm in keep_exploiters if nm in full_set]
    extra_force_keep: List[str] = []
    if force_keep:
        unknown_force = [nm for nm in force_keep if nm not in full_set]
        if unknown_force:
            raise ValueError(f"--force-keep agents not in payoff matrix: {unknown_force}")
        extra_force_keep = list(dict.fromkeys(force_keep))
    seed_keep = list(dict.fromkeys(farming_keep + anchor_keep + exp_keep + extra_force_keep))

    res = prune_to_lossless_core(data, seed_keep, tol_pp=tol_pp, canonical_defender=canonical_defender)
    core_names: List[str] = res["core_names"]
    pruned_names: List[str] = res["pruned_names"]
    restored: List[Dict[str, Any]] = res["restored"]
    cmp_res: Dict[str, Any] = res["comparison"]

    # Sanity-check our recomputed full-matrix LPs against recorded JSON meta (if present)
    recorded_checks: Dict[str, float] = {}
    meta_pairs = [
        ("all_main_lp", meta.get("deploy_minimax", {}).get("minimax_attacker_wr_pct")),
        ("all_mains_ge75_farm_lp", (meta.get("constrained_ge75_farm_all_lp") or {}).get("minimax_attacker_wr_pct")),
        ("canonical_deploy_75_85_lp", (meta.get("canonical_deploy_75_85_lp") or {}).get("minimax_attacker_wr_pct")),
        ("canonical_deploy_80_85_lp", (meta.get("canonical_deploy_80_85_lp") or {}).get("minimax_attacker_wr_pct")),
        ("canonical_deploy_75_80_lp", (meta.get("canonical_deploy_75_80_lp") or {}).get("minimax_attacker_wr_pct")),
        ("all_mains_ge65_farm_lp", (meta.get("constrained_ge65_farm_lp") or {}).get("minimax_attacker_wr_pct")),
        ("vetted_ge65_farm_lp", (meta.get("vetted_ge65_farm_lp") or {}).get("minimax_attacker_wr_pct")),
        (
            "farming_only_all_lp",
            (meta.get("farming_only_all_lp") or meta.get("farming_only_lp") or {}).get("minimax_attacker_wr_pct"),
        ),
        (
            "farming_only_vetted_lp",
            (meta.get("farming_only_canonical_lp") or meta.get("vetted_farming_only_lp") or {}).get("minimax_attacker_wr_pct"),
        ),
    ]
    for vkey, rec_val in meta_pairs:
        if rec_val is not None and vkey in cmp_res["variants"]:
            recomp = float(cmp_res["variants"][vkey]["full_minimax_wr_pct"])
            recorded_checks[vkey] = round(recomp - float(rec_val), 6)

    cache_info = _verify_cache_coverage(
        payoff_cache,
        full_names,
        core_names,
        paths,
        data["sim_hash"],
        data["mask_version"],
        data["games_per_pair"],
        seed_start=seed_start,
        seed_end=seed_end,
    )
    ckpt_meta_info = _inspect_kept_checkpoints_cpu(core_names, paths)
    if require_unmasked and not ckpt_meta_info["all_kept_unmasked"]:
        raise RuntimeError(
            f"Unmasked checkpoint verification failed: missing={ckpt_meta_info['missing_kept_files']}, "
            f"masked={ckpt_meta_info['masked_kept_agents']}"
        )

    shas = cache_info["shas"]
    savings = compute_h2h_pair_savings(
        len(full_names),
        len(core_names),
        games_per_pair=data["games_per_pair"],
        new_agents_per_stage=new_agents_per_stage,
    )

    dep_wr_map = meta.get("deploy_minimax", {}).get("attacker_wr_vs_deploy", {})
    farming_seed_set = set(farming_keep)
    anchor_seed_set = set(anchor_keep)
    exp_seed_set = set(exp_keep)
    force_keep_set = set(extra_force_keep)
    restored_set = {r["name"] for r in restored}

    kept_agents: List[Dict[str, Any]] = []
    for nm in core_names:
        kept_agents.append(
            {
                "name": nm,
                "role": roles[nm],
                "category": _categorize_kept(
                    nm, roles[nm], farming_seed_set, anchor_seed_set, exp_seed_set, restored_set, force_keep_set
                ),
                "is_farming_main": _is_farming_main(nm, roles[nm]),
                "is_vetted_farming": nm in vetted_pool,
                "path": paths[nm],
                "exists_on_disk": ckpt_meta_info["exists_map"].get(nm, False),
                "forbid_subbrf_farm_p2": ckpt_meta_info["forbid_subbrf_farm_p2_map"].get(nm),
                "sha256": shas.get(nm, ""),
                "vs_full_deploy_wr_pct": round(100.0 * float(dep_wr_map[nm]), 2) if nm in dep_wr_map else None,
            }
        )

    pruned_agents: List[Dict[str, Any]] = []
    for nm in pruned_names:
        pruned_agents.append(
            {
                "name": nm,
                "role": roles[nm],
                "is_farming_main": _is_farming_main(nm, roles[nm]),
                "path": paths[nm],
                "sha256": shas.get(nm, ""),
                "vs_full_deploy_wr_pct": round(100.0 * float(dep_wr_map[nm]), 2) if nm in dep_wr_map else None,
                "reason": "dominated_or_redundant_0.00pp_lp_delta",
            }
        )

    manifest = {
        "schema": "v5_active_lp_core_v1",
        "timestamp_utc": _utc_now(),
        "source_payoff_json": str(payoff_json.resolve()),
        "source_payoff_cache": str(payoff_cache.resolve()) if payoff_cache else "",
        "env": {
            "sim_hash": data["sim_hash"],
            "mask_version": data["mask_version"],
            "games_per_pair": data["games_per_pair"],
            "seed_start": int(seed_start),
            "seed_end": int(seed_end),
        },
        "summary": {
            "full_agent_count": len(full_names),
            "core_agent_count": len(core_names),
            "pruned_agent_count": len(pruned_names),
            "core_mains_count": sum(1 for a in kept_agents if a["role"] == "main"),
            "core_farming_mains_count": sum(1 for a in kept_agents if a["is_farming_main"]),
            "core_anchor_mains_count": sum(1 for a in kept_agents if a["role"] == "main" and not a["is_farming_main"]),
            "core_exploiters_count": sum(1 for a in kept_agents if a["role"] == "exploiter"),
            "tol_pp": float(tol_pp),
            "lp_variants_checked": len(_active_minimax_variants(res["full_sols"])),
            "vetted_pool_source": data.get("vetted_pool_source", "vetted_pool"),
            "canonical_defender": canon_def,
            "lossless_verified": bool(cmp_res["all_ok"]),
            "max_lp_delta_pp": round(float(cmp_res["max_abs_delta_pp"]), 6),
            "max_weight_delta_pp": round(float(cmp_res["max_weight_delta_pp"]), 6),
            "max_full_pool_leakage_pp": round(float(cmp_res["max_leakage_pp"]), 6),
            "restored_count": len(restored),
            "restored_agents": restored,
            "all_kept_exist_on_disk": bool(ckpt_meta_info["all_kept_exist_on_disk"]),
            "all_kept_unmasked": bool(ckpt_meta_info["all_kept_unmasked"]),
            "missing_kept_files": ckpt_meta_info["missing_kept_files"],
            "masked_kept_agents": ckpt_meta_info["masked_kept_agents"],
            "cache_verified": bool(cache_info.get("cache_verified", False)),
            "cache_missing_pairs_core": cache_info.get("cache_missing_pairs_core"),
            "cache_missing_pairs_full": cache_info.get("cache_missing_pairs_full"),
            "recorded_meta_repro_diff_pp": recorded_checks,
        },
        "h2h_pair_savings": savings,
        "lp_verification": cmp_res["variants"],
        "vetted_farming_pool": sorted(vetted_pool & set(core_names)),
        "kept_names": core_names,
        "kept_roles": {a["name"]: a["role"] for a in kept_agents},
        "kept_paths": {a["name"]: a["path"] for a in kept_agents},
        "kept_agents": kept_agents,
        "pruned_names": pruned_names,
        "pruned_agents": pruned_agents,
    }
    return manifest


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Lossless Active LP Core Pruning Utility for V5 PSRO / Offside-Farm Leagues"
    )
    p.add_argument(
        "--payoff-json",
        default="logs/offside_farm_s10/payoff_28x28_lp.json",
        help="Input full payoff matrix JSON (default: logs/offside_farm_s10/payoff_28x28_lp.json)",
    )
    p.add_argument(
        "--payoff-cache",
        "--cache-json",
        dest="payoff_cache",
        default="logs/offside_farm_s10/payoff_cache.json",
        help="Optional payoff_cache.json to verify 0 missing pairs & SHA-256 integrity",
    )
    p.add_argument(
        "--out-json",
        default="logs/offside_farm_s10/active_lp_core_s11.json",
        help="Output active LP core manifest JSON path",
    )
    p.add_argument(
        "--tol-pp",
        type=float,
        default=1e-6,
        help="Max allowed LP delta in percentage points across ALL LP variants (default: 1e-6)",
    )
    p.add_argument(
        "--keep-farming-mains",
        nargs="+",
        default=None,
        help="Seed recent vetted/top Farming mains to retain in the active LP core (auto-selected if omitted)",
    )
    p.add_argument(
        "--keep-anchor-mains",
        nargs="+",
        default=None,
        help="Seed orthogonal 0-Farm M4/Anchor & canonical defender mains to retain (auto-selected if omitted)",
    )
    p.add_argument(
        "--keep-exploiters",
        nargs="+",
        default=None,
        help="Seed active/top exploiters to retain in the active LP core (auto-selected if omitted)",
    )
    p.add_argument(
        "--target-stage",
        type=int,
        choices=sorted(STAGE_PRESETS.keys()),
        default=None,
        help="Optional explicit stage preset (8, 11, 12, 13, 14, 15, 16, 17, 18, 19); auto-detected from payoff JSON if omitted",
    )
    p.add_argument(
        "--stage15-preset",
        action="store_true",
        default=False,
        help="Shorthand for --target-stage 15 (14-agent Lossless Stage-15 Active Core)",
    )
    p.add_argument(
        "--stage16-preset",
        action="store_true",
        default=False,
        help="Shorthand for --target-stage 16 (14-agent Lossless Stage-16 Active Core)",
    )
    p.add_argument(
        "--stage17-preset",
        action="store_true",
        default=False,
        help="Shorthand for --target-stage 17 (14-agent Lossless Stage-17 Active Core)",
    )
    p.add_argument(
        "--stage18-preset",
        action="store_true",
        default=False,
        help="Shorthand for --target-stage 18 (14-agent Lossless Stage-18 Active Core)",
    )
    p.add_argument(
        "--stage19-preset",
        action="store_true",
        default=False,
        help="Shorthand for --target-stage 19 (14-agent Lossless Stage-19 Active Core)",
    )
    p.add_argument(
        "--force-keep",
        nargs="+",
        default=None,
        help="Additional agent names to force-keep in the active LP core (e.g. exp_farm7_self)",
    )
    p.add_argument(
        "--canonical-defender",
        default=None,
        help="Optional canonical defender name for Canonical [75-80%%]F LP (auto-detected if omitted)",
    )
    p.add_argument(
        "--require-unmasked",
        action="store_true",
        default=False,
        help="Fail if any kept checkpoint is missing or has forbid_subbrf_farm_p2 != False",
    )
    p.add_argument(
        "--new-agents-per-stage",
        type=int,
        default=5,
        help="New agents added in next stage for computing total stage H2H pair savings (default: 5)",
    )
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    payoff_json = Path(args.payoff_json)
    payoff_cache = Path(args.payoff_cache) if str(args.payoff_cache).strip() else None
    out_json = Path(args.out_json)

    preset_flags = [
        (bool(args.stage15_preset), 15, "--stage15-preset"),
        (bool(args.stage16_preset), 16, "--stage16-preset"),
        (bool(args.stage17_preset), 17, "--stage17-preset"),
        (bool(args.stage18_preset), 18, "--stage18-preset"),
        (bool(args.stage19_preset), 19, "--stage19-preset"),
    ]
    active_presets = [(st, flg) for active, st, flg in preset_flags if active]
    if len(active_presets) > 1:
        raise ValueError(f"Cannot specify multiple stage presets: {', '.join(flg for _, flg in active_presets)}")
    if len(active_presets) == 1:
        target_stage = active_presets[0][0]
    else:
        target_stage = args.target_stage

    manifest = build_active_lp_core_manifest(
        payoff_json,
        payoff_cache=payoff_cache,
        keep_farming_mains=args.keep_farming_mains,
        keep_anchor_mains=args.keep_anchor_mains,
        keep_exploiters=args.keep_exploiters,
        force_keep=args.force_keep,
        target_stage=target_stage,
        canonical_defender=args.canonical_defender,
        require_unmasked=bool(args.require_unmasked),
        tol_pp=float(args.tol_pp),
        new_agents_per_stage=int(args.new_agents_per_stage),
    )

    out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_json.with_suffix(out_json.suffix + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, out_json)

    s = manifest["summary"]
    sav = manifest["h2h_pair_savings"]
    print(
        f"[LP-CORE-PRUNE] {s['full_agent_count']} -> {s['core_agent_count']} agents "
        f"({s['core_farming_mains_count']} farm mains + {s['core_anchor_mains_count']} anchor/def mains "
        f"+ {s['core_exploiters_count']} exploiters; {s['pruned_agent_count']} pruned, "
        f"{s['restored_count']} restored) | lp_variants={s['lp_variants_checked']}+Nash "
        f"| lossless={s['lossless_verified']} | max_delta={s['max_lp_delta_pp']:.6f}pp "
        f"| max_w_delta={s['max_weight_delta_pp']:.6f}pp | max_leakage={s['max_full_pool_leakage_pp']:.6f}pp "
        f"| unmasked_ok={s['all_kept_unmasked']} | cache_ok={s['cache_verified']}"
    )
    for key in MINIMAX_LP_VARIANTS:
        if key not in manifest["lp_verification"]:
            continue
        vr = manifest["lp_verification"][key]
        print(
            f"  - {key:26s}: full={vr['full_minimax_wr_pct']:6.4f}% | core={vr['core_minimax_wr_pct']:6.4f}% "
            f"| delta={vr['delta_pp']:+.6f}pp | w_diff={vr['max_weight_delta_pp']:.6f}pp "
            f"| full_leak={vr['full_pool_leakage_pp']:+.6f}pp | worst={vr['core_worst_attacker']}"
        )
    sn = manifest["lp_verification"]["symmetric_nash"]
    print(
        f"  - {'symmetric_nash':26s}: core_expl_vs_full={sn['core_exploitability_vs_full_pool_pp']:.6f}pp "
        f"| w_diff={sn['max_weight_delta_pp']:.6f}pp"
    )
    print(
        f"[H2H-SAVINGS] Core pairs={sav['core_existing_pairs']}/{sav['full_existing_pairs']} "
        f"| per 1st new agent: {sav['pairs_saved_per_new_agent']} pairs saved "
        f"({sav['pairs_saved_per_new_agent_pct']:.2f}%, {sav['games_saved_per_new_agent']:,} games) "
        f"| per {sav['default_stage_new_agents']}-agent stage: "
        f"{sav['default_stage_core_new_pairs']} vs {sav['default_stage_full_new_pairs']} pairs "
        f"({sav['default_stage_pairs_saved']} pairs saved, {sav['default_stage_pairs_saved_pct']:.2f}%, "
        f"{sav['default_stage_games_saved']:,} games)"
    )
    print(f"[LP-CORE-PRUNE] Wrote verified active LP core manifest -> {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
