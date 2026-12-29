#!/usr/bin/env python3
"""
Efficiency Pass Item #2 — Lossless Active LP Core Pruning Utility (`scripts/prune_lp_core.py`).

Reads a full V5 payoff matrix JSON (e.g. `logs/offside_farm_s7/payoff_42x42_lp.json`)
and optional `payoff_cache.json`, identifies a compact, strictly lossless active LP core
(~16-20 agents out of 42), verifies exact LP equivalence (<= 0.001% / 0.00 pp delta)
across ALL LP variants:
  1. All-Main Exact LP
  2. All-Mains >=65%-Farm Exact LP
  3. Vetted >=65%-Farm Exact LP
  4a. 100% Farm-Only Exact LP (All Farming Mains)
  4b. 100% Farm-Only Exact LP (Vetted Farming Mains)
  5. Symmetric Zero-Sum Nash LP (bonus check)

Iteratively restores any pruned agent that shifts ANY LP variant by > `--tol-pp`
(or causes any full-pool attacker leakage > `--tol-pp`), verifies `payoff_cache.json`
integrity for every kept agent, and emits a self-contained manifest JSON (default:
`logs/offside_farm_s7/active_lp_core_s8.json`).

Strictly CPU-only (pure NumPy / Python).
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from rl.nash_psro import (
    PayoffMatrixCache,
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

MINIMAX_LP_VARIANTS: Tuple[str, ...] = (
    "all_main_lp",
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

    vetted_pool: Set[str] = set(
        str(x) for x in meta.get("vetted_farming_only_lp", {}).get("vetted_pool", [])
    )
    if not vetted_pool:
        vetted_pool = {
            nm for nm in names if _is_farming_main(nm, roles_map[nm]) and nm.startswith(("farm_s6_", "farm_s7_"))
        }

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
        "matrix": M,
        "sim_hash": str(meta.get("sim_hash") or raw.get("env", {}).get("sim_hash", "")),
        "mask_version": str(meta.get("mask_version") or raw.get("env", {}).get("mask_version", "")),
        "games_per_pair": int(meta.get("games_per_pair") or raw.get("h2h", {}).get("games_per_pair", 400)),
    }


def solve_all_lp_variants(
    M_full: np.ndarray,
    full_names: Sequence[str],
    sub_names: Sequence[str],
    roles: Mapping[str, str],
    vetted_pool: Set[str],
) -> Dict[str, Any]:
    """
    Solves ALL 5 exact minimax deploy LP variants + Symmetric Zero-Sum Nash on `sub_names`:
      1. `all_main_lp`            : All Mains eligible vs all attackers in `sub_names`
      2. `all_mains_ge65_farm_lp` : All Mains with FarmShare >= 65%
      3. `vetted_ge65_farm_lp`    : Vetted Farming Mains + Non-Farming Mains with FarmShare >= 65%
      4. `farming_only_all_lp`    : 100% Farm-Only (All Farming Mains)
      5. `farming_only_vetted_lp` : 100% Farm-Only (Vetted Farming Mains)
      6. `symmetric_nash`         : Exact symmetric zero-sum Nash over `sub_names`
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

    if not elig_all_mains:
        raise ValueError("Subset contains no main agents")
    if not elig_farm_mains:
        raise ValueError("Subset contains no farming main agents")
    if not elig_vetted_farm:
        raise ValueError("Subset contains no vetted farming main agents")

    dm_all = solve_restricted_minimax_deploy(Ms, eligible_indices=elig_all_mains, names=list(sub_names))
    dm_ge65_all = solve_basin_floored_deploy_minimax(
        Ms,
        eligible_indices=elig_all_mains,
        basin_groups={"farming": elig_farm_mains},
        min_basin_weight=0.65,
        hard_basins=["farming"],
        max_penalty_pp=100.0,
        attacker_indices=all_att,
        names=list(sub_names),
    )
    dm_ge65_vet = solve_basin_floored_deploy_minimax(
        Ms,
        eligible_indices=elig_vetted_plus_nonfarm,
        basin_groups={"farming": elig_vetted_farm},
        min_basin_weight=0.65,
        hard_basins=["farming"],
        max_penalty_pp=100.0,
        attacker_indices=all_att,
        names=list(sub_names),
    )
    dm_farm_all = solve_restricted_minimax_deploy(Ms, eligible_indices=elig_farm_mains, names=list(sub_names))
    dm_farm_vet = solve_restricted_minimax_deploy(Ms, eligible_indices=elig_vetted_farm, names=list(sub_names))
    sym_nash = solve_symmetric_nash(Ms, n_boot=0)

    return {
        "all_main_lp": dm_all,
        "all_mains_ge65_farm_lp": dm_ge65_all,
        "vetted_ge65_farm_lp": dm_ge65_vet,
        "farming_only_all_lp": dm_farm_all,
        "farming_only_vetted_lp": dm_farm_vet,
        "symmetric_nash": sym_nash,
    }


def evaluate_core_vs_full(
    M_full: np.ndarray,
    full_names: Sequence[str],
    core_names: Sequence[str],
    full_sols: Mapping[str, Any],
    core_sols: Mapping[str, Any],
    tol_pp: float,
) -> Dict[str, Any]:
    """
    Compares every LP variant solved on `core_names` against the full `N x N` reference:
      - `delta_pp` = `core_minimax_wr_pct - full_minimax_wr_pct`
      - `max_weight_delta_pp` = max absolute deploy weight difference over all `N` agents
      - `full_pool_leakage_pp` = max attacker WR over ALL `N` agents against `w_core` minus `full_minimax_wr_pct`
    """
    name_to_full_idx = {nm: i for i, nm in enumerate(full_names)}
    n = len(full_names)
    variants_report: Dict[str, Any] = {}
    max_abs_delta_pp = 0.0
    max_weight_delta_pp = 0.0
    max_leakage_pp = 0.0
    all_ok = True

    for key in MINIMAX_LP_VARIANTS:
        sf = full_sols[key]
        sc = core_sols[key]
        full_wr_pct = 100.0 * float(sf["minimax_attacker_wr"])
        core_wr_pct = 100.0 * float(sc["minimax_attacker_wr"])
        delta_pp = core_wr_pct - full_wr_pct

        wf = {str(k): float(v) for k, v in sf["weights_by_name"].items()}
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

        ok = (abs(delta_pp) <= tol_pp) and (abs(leakage_pp) <= tol_pp)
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
            "lossless_ok": ok,
        }

    # Bonus: Symmetric Zero-Sum Nash verification
    nf = full_sols["symmetric_nash"]
    nc = core_sols["symmetric_nash"]
    nf_w = {nm: float(w) for nm, w in zip(full_names, nf.weights.tolist())}
    nc_w = {nm: float(w) for nm, w in zip(core_names, nc.weights.tolist())}
    nash_w_diff_pp = 100.0 * max(abs(nf_w.get(nm, 0.0) - nc_w.get(nm, 0.0)) for nm in full_names)
    w_nash_full = np.array([nc_w.get(nm, 0.0) for nm in full_names], dtype=np.float64)
    nash_expl_vs_full_pp = 100.0 * max(0.0, float(np.max(M_full @ w_nash_full) - 0.5))
    nash_ok = nash_expl_vs_full_pp <= tol_pp
    all_ok = all_ok and nash_ok
    variants_report["symmetric_nash"] = {
        "full_exploitability_pp": round(100.0 * float(nf.exploitability), 6),
        "core_exploitability_pp": round(100.0 * float(nc.exploitability), 6),
        "core_exploitability_vs_full_pool_pp": round(nash_expl_vs_full_pp, 6),
        "max_weight_delta_pp": round(nash_w_diff_pp, 6),
        "full_weights_pct": {k: round(100.0 * v, 4) for k, v in nf_w.items() if v > 1e-4},
        "core_weights_pct": {k: round(100.0 * v, 4) for k, v in nc_w.items() if v > 1e-4},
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
    tol_pp: float = 0.001,
) -> Dict[str, Any]:
    """
    Starts from `seed_keep_names` and iteratively restores any pruned agent needed
    to achieve exact losslessness (`<= tol_pp` across ALL 5 minimax LP variants,
    full-pool attacker leakage, and Symmetric Nash).
    """
    full_names: List[str] = list(data["names"])
    roles: Dict[str, str] = dict(data["roles"])
    vetted_pool: Set[str] = set(data["vetted_pool"])
    M_full: np.ndarray = data["matrix"]

    full_set = set(full_names)
    unknown = [nm for nm in seed_keep_names if nm not in full_set]
    if unknown:
        raise ValueError(f"Requested seed keep agents not in payoff matrix: {unknown}")

    full_sols = solve_all_lp_variants(M_full, full_names, full_names, roles, vetted_pool)

    kept_set: Set[str] = set(seed_keep_names)
    restored: List[Dict[str, Any]] = []

    while True:
        # Preserve original ordering from full_names for deterministic matrices
        core_names = [nm for nm in full_names if nm in kept_set]
        core_sols = solve_all_lp_variants(M_full, full_names, core_names, roles, vetted_pool)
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

        # Priority 1: Any pruned agent with positive primal weight in a failing full LP
        # or worst full-pool attacker violating core_sols!
        for key in MINIMAX_LP_VARIANTS:
            vr = cmp_res["variants"][key]
            if vr["lossless_ok"]:
                continue
            # Check worst full-pool attacker leakage first
            worst_att = vr["full_pool_worst_attacker_vs_core"]
            if vr["full_pool_leakage_pp"] > tol_pp and worst_att not in kept_set:
                chosen = worst_att
                chosen_reason = f"attacker_leakage({key}: +{vr['full_pool_leakage_pp']:.4f}pp)"
                break
            # Check missing primal support from full LP
            full_w = full_sols[key]["weights_by_name"]
            missing_primal = [(float(w), nm) for nm, w in full_w.items() if float(w) > 1e-6 and nm not in kept_set]
            if missing_primal:
                missing_primal.sort(reverse=True)
                chosen = missing_primal[0][1]
                chosen_reason = f"primal_support({key}: w={100.0 * missing_primal[0][0]:.2f}%)"
                break
            # Check missing dual attacker support from full LP
            full_dw = full_sols[key].get("attacker_weights_by_name", {})
            missing_dual = [(float(w), nm) for nm, w in full_dw.items() if float(w) > 1e-6 and nm not in kept_set]
            if missing_dual:
                missing_dual.sort(reverse=True)
                chosen = missing_dual[0][1]
                chosen_reason = f"dual_support({key}: w={100.0 * missing_dual[0][0]:.2f}%)"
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
                trial_sols = solve_all_lp_variants(M_full, full_names, trial_names, roles, vetted_pool)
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
) -> str:
    if name in restored_names:
        return "restored_for_lossless_lp"
    if name in farming_seed:
        return "recent_vetted_or_top_farming_main"
    if name in anchor_seed:
        return "orthogonal_0farm_anchor_main"
    if name in exp_seed:
        return "active_top_exploiter"
    return "farming_main" if _is_farming_main(name, role) else role


def build_active_lp_core_manifest(
    payoff_json: Path,
    *,
    payoff_cache: Optional[Path] = None,
    keep_farming_mains: Sequence[str] = DEFAULT_KEEP_FARMING_MAINS,
    keep_anchor_mains: Sequence[str] = DEFAULT_KEEP_ANCHOR_MAINS,
    keep_exploiters: Sequence[str] = DEFAULT_KEEP_EXPLOITERS,
    tol_pp: float = 0.001,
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

    full_set = set(full_names)
    farming_keep = [nm for nm in keep_farming_mains if nm in full_set]
    anchor_keep = [nm for nm in keep_anchor_mains if nm in full_set]
    exp_keep = [nm for nm in keep_exploiters if nm in full_set]
    seed_keep = list(dict.fromkeys(farming_keep + anchor_keep + exp_keep))

    res = prune_to_lossless_core(data, seed_keep, tol_pp=tol_pp)
    core_names: List[str] = res["core_names"]
    pruned_names: List[str] = res["pruned_names"]
    restored: List[Dict[str, Any]] = res["restored"]
    cmp_res: Dict[str, Any] = res["comparison"]

    # Sanity-check our recomputed full-matrix LPs against recorded JSON meta (if present)
    recorded_checks: Dict[str, float] = {}
    meta_pairs = [
        ("all_main_lp", meta.get("deploy_minimax", {}).get("minimax_attacker_wr_pct")),
        ("all_mains_ge65_farm_lp", meta.get("constrained_ge65_farm_lp", {}).get("minimax_attacker_wr_pct")),
        ("vetted_ge65_farm_lp", meta.get("vetted_ge65_farm_lp", {}).get("minimax_attacker_wr_pct")),
        ("farming_only_all_lp", meta.get("farming_only_lp", {}).get("minimax_attacker_wr_pct")),
        ("farming_only_vetted_lp", meta.get("vetted_farming_only_lp", {}).get("minimax_attacker_wr_pct")),
    ]
    for vkey, rec_val in meta_pairs:
        if rec_val is not None:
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
    restored_set = {r["name"] for r in restored}

    kept_agents: List[Dict[str, Any]] = []
    for nm in core_names:
        kept_agents.append(
            {
                "name": nm,
                "role": roles[nm],
                "category": _categorize_kept(
                    nm, roles[nm], farming_seed_set, anchor_seed_set, exp_seed_set, restored_set
                ),
                "is_farming_main": _is_farming_main(nm, roles[nm]),
                "is_vetted_farming": nm in vetted_pool,
                "path": paths[nm],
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
            "lossless_verified": bool(cmp_res["all_ok"]),
            "max_lp_delta_pp": round(float(cmp_res["max_abs_delta_pp"]), 6),
            "max_weight_delta_pp": round(float(cmp_res["max_weight_delta_pp"]), 6),
            "max_full_pool_leakage_pp": round(float(cmp_res["max_leakage_pp"]), 6),
            "restored_count": len(restored),
            "restored_agents": restored,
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
        default="logs/offside_farm_s7/payoff_42x42_lp.json",
        help="Input full payoff matrix JSON (default: logs/offside_farm_s7/payoff_42x42_lp.json)",
    )
    p.add_argument(
        "--payoff-cache",
        default="logs/offside_farm_s7/payoff_cache.json",
        help="Optional payoff_cache.json to verify 0 missing pairs & SHA-256 integrity",
    )
    p.add_argument(
        "--out-json",
        default="logs/offside_farm_s7/active_lp_core_s8.json",
        help="Output active LP core manifest JSON path",
    )
    p.add_argument(
        "--tol-pp",
        type=float,
        default=0.001,
        help="Max allowed LP delta in percentage points across ALL LP variants (default: 0.001)",
    )
    p.add_argument(
        "--keep-farming-mains",
        nargs="+",
        default=list(DEFAULT_KEEP_FARMING_MAINS),
        help="Seed recent vetted/top Farming mains to retain in the active LP core",
    )
    p.add_argument(
        "--keep-anchor-mains",
        nargs="+",
        default=list(DEFAULT_KEEP_ANCHOR_MAINS),
        help="Seed orthogonal 0-Farm M4/Anchor mains to retain in the active LP core",
    )
    p.add_argument(
        "--keep-exploiters",
        nargs="+",
        default=list(DEFAULT_KEEP_EXPLOITERS),
        help="Seed active/top exploiters to retain in the active LP core",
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

    manifest = build_active_lp_core_manifest(
        payoff_json,
        payoff_cache=payoff_cache,
        keep_farming_mains=args.keep_farming_mains,
        keep_anchor_mains=args.keep_anchor_mains,
        keep_exploiters=args.keep_exploiters,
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
        f"({s['core_farming_mains_count']} farm mains + {s['core_anchor_mains_count']} anchor mains "
        f"+ {s['core_exploiters_count']} exploiters; {s['pruned_agent_count']} pruned, "
        f"{s['restored_count']} restored) | lossless={s['lossless_verified']} "
        f"| max_delta={s['max_lp_delta_pp']:.6f}pp | max_w_delta={s['max_weight_delta_pp']:.6f}pp "
        f"| max_leakage={s['max_full_pool_leakage_pp']:.6f}pp | cache_ok={s['cache_verified']}"
    )
    for key in MINIMAX_LP_VARIANTS:
        vr = manifest["lp_verification"][key]
        print(
            f"  - {key:24s}: full={vr['full_minimax_wr_pct']:6.4f}% | core={vr['core_minimax_wr_pct']:6.4f}% "
            f"| delta={vr['delta_pp']:+.6f}pp | w_diff={vr['max_weight_delta_pp']:.6f}pp "
            f"| full_leak={vr['full_pool_leakage_pp']:+.6f}pp | worst={vr['core_worst_attacker']}"
        )
    sn = manifest["lp_verification"]["symmetric_nash"]
    print(
        f"  - {'symmetric_nash':24s}: core_expl_vs_full={sn['core_exploitability_vs_full_pool_pp']:.6f}pp "
        f"| w_diff={sn['max_weight_delta_pp']:.6f}pp"
    )
    print(
        f"[H2H-SAVINGS] Core pairs={sav['core_existing_pairs']}/{sav['full_existing_pairs']} "
        f"| per 1st new S8 agent: {sav['pairs_saved_per_new_agent']} pairs saved "
        f"({sav['pairs_saved_per_new_agent_pct']:.2f}%, {sav['games_saved_per_new_agent']:,} games) "
        f"| per {sav['default_stage_new_agents']}-agent S8 stage: "
        f"{sav['default_stage_core_new_pairs']} vs {sav['default_stage_full_new_pairs']} pairs "
        f"({sav['default_stage_pairs_saved']} pairs saved, {sav['default_stage_pairs_saved_pct']:.2f}%, "
        f"{sav['default_stage_games_saved']:,} games)"
    )
    print(f"[LP-CORE-PRUNE] Wrote verified active LP core manifest -> {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
