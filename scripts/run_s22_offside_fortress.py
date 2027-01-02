"""
Wave-3 Offside Fortress (`s22_offside_fortress`) Training & Certification
Orchestrator (`scripts/run_s22_offside_fortress.py`).

Modeled cleanly on `scripts/run_s21_offside_specialist.py` to fix Portfolio v2's
`HOLD_V1` Offside root cause:
  - `main_s21_offside` walled `rt_v2_off_s1_main` (`46.5%`) and `rt_s21_s3_rush`
    (`22.25%`), **but** `rt_v2_off_s2_cross` (`u500`, R13-16 cross-rush) broke
    through all 3 Offside route members (`s21_offside 90.0%`, `s16 82.5%`,
    `s18 81.5%`), and `rt_v2_off_s3_rush` reached `80.5%` vs `s21_offside`
    (while `s18` held it at `26.5%`).

Exact Wave-3 Fortress Design (resumable via `.done_*.json` step markers):
  - Step 0: Curate `pool_s22_offside` (ALL 30 of `pool_offside_30` + ALL 6 `s20`
            Offside checkpoints + the 6 Portfolio-v2 & `s21` Offside breakers
            pinned at targeted prior weights [`rt_v2_off_s2_cross=0.18`,
            `rt_v2_off_s3_rush=0.12`, `rt_s21_off_s2_cross=0.08`,
            `rt_v2_off_s1_main=0.08`, `rt_s21_off_s1_main=0.06`,
            `rt_s21_off_s3_rush=0.05`] + `main_s21_offside_snap`,
            `exp_farm18_cross`, `offside_s18_rush_defender`, and M4 anchors
            [`r17_s3_tempo_jugg`, `r17_s2_jugg_def`, `r17_s4_jugg_macro`];
            ZERO Long-4-only models), validate ONE unified `weights` JSON via
            `rl.train_v5.load_and_validate_pfsp_init_weights(...,
            default_single_cap=0.22, pfsp_mode="nash_adapt")`, and hardlink into
            `checkpoints_s22_offside/pool_s22_offside/`.
  - Step 1: Pure-RL 100% Offside training warm-started from
            `checkpoints_s21_offside/main_s21_offside.pt` (`350u @ 42k`,
            `mode=35`, `N=256`, `T=256`, `save_every=50` -> `ckpt_u200.pt`,
            `ckpt_u250.pt`, `ckpt_u300.pt`, `ckpt_u350.pt`, Search v8
            `12 SP + 12 PFSP = 24` Offside roots with `--search-max-per-map 12`,
            `--shaping 0.0`, `--kl-anchor-coef 0.0`, `--sim2real`,
            `forbid_subbrf_farm_p2 = False`).
  - Step 2: Select best iterate across `{u250, u300, u350}` on `Offside Full`
            (`DfaRef`, `R13P`, `M2`, `M4`, `M5`) + **Top-12 Frozen Breakers**
            (`200g` mirrored @ `42k` each) -> promote winner to
            `checkpoints_s22_offside/main_s22_offside.pt`.
  - Step 3: Critic diagnostics (`A_pre20`, `R7`) + optional `--run-redteam`
            (defaults to `False` since Portfolio v3 runs all 3 fresh `500u`
            `mode=0` Offside red-teams right after) + write
            `logs/s22_offside_fortress/summary.json` (schema-compatible with
            `scripts/run_portfolio_v2_certification.py`) +
            `docs/s22_offside_fortress_report.md` + prune intermediate checkpoints.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

os.environ.setdefault("RAYON_NUM_THREADS", str(max(1, (os.cpu_count() or 12) - 1)))

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl.map_partitions import resolve_map_paths
from rl.train_v5 import (
    load_and_validate_pfsp_init_weights,
    parse_args as train_v5_parse_args,
)
from scripts.build_portfolio_v2 import classify_attackers_by_role
from scripts.run_phase2_search_ab import _extract_offside_details
from scripts.run_phase2_search_v5 import (
    LONG4_ARCHIVE_REL,
    OFFSIDE_MAP_REL,
    _c_free_gb,
    _link_or_copy,
    _parse_train_curve,
    _run_cmd,
    _utc_now,
    _write_json_atomic,
    run_h2h_worker,
)
from scripts.run_s21_offside_specialist import (
    CROSS_INIT_REL,
    DUAL_LAYER_REDTEAM_CAP_PCT,
    OPTIONAL_S20_OFFSIDE_SPECS,
    POOL_OFFSIDE_30_SPECS,
    RUSH_INIT_REL,
    SUPERHUMAN_REDTEAM_TARGET_PCT,
    build_redteam_s21_cmd,
    combine_weighted_h2h,
    parse_s21_search_telemetry,
)

PY_EXE = sys.executable

# =============================================================================
# Canonical Constants & Source Paths
# =============================================================================

DEFAULT_INIT_CKPT_REL = "checkpoints_s21_offside/main_s21_offside.pt"
DEFAULT_CKPT_ROOT_REL = "checkpoints_s22_offside"
DEFAULT_LOG_ROOT_REL = "logs/s22_offside_fortress"
DEFAULT_REPORT_MD_REL = "docs/s22_offside_fortress_report.md"

DEFAULT_UPDATES = 350
DEFAULT_SAVE_EVERY = 50
DEFAULT_SEED = 225001
DEFAULT_REDTEAM_UPDATES = 500

# Single cap >= 0.18 so #1 priority `rt_v2_off_s2_cross` (0.18) is never clipped
# and can adapt upward to 0.22 under `nash_adapt`!
PFSP_SINGLE_CAP = 0.22
PFSP_MIN_FLOOR = 0.005
PFSP_MIN_EXPLORE = 20

# Reference champions for Step 3 critic diagnostics comparison
DIAG_REFERENCE_CKPTS: Dict[str, Tuple[str, str]] = {
    "s21_offside": ("main_s21_offside", "checkpoints_s21_offside/main_s21_offside.pt"),
    "s16": ("main_s16_search_v4", "checkpoints_phase2_v4/main_s16_search_v4.pt"),
    "s18": ("main_s18_search_v6", "checkpoints_phase2_v6/main_s18_search_v6.pt"),
    "s19": ("main_s19_search_v7", "checkpoints_phase2_v7/main_s19_search_v7.pt"),
}

# Exact pinned priority prior weights for Portfolio-v2 & s21 Offside breakers
# Sum = 0.18 + 0.12 + 0.08 + 0.08 + 0.06 + 0.05 = 0.57 (57.0% targeted mass!)
PRIORITY_BREAKER_SPECS: Tuple[Tuple[str, str, float, str], ...] = (
    # (name, group, exact_prior_weight, rel_path)
    ("rt_v2_off_s2_cross",  "cross_tempo", 0.18, "checkpoints_portfolio_v2/rt_v2_off_s2_cross/best.pt"),
    ("rt_v2_off_s3_rush",   "rusher",      0.12, "checkpoints_portfolio_v2/rt_v2_off_s3_rush/best.pt"),
    ("rt_s21_off_s2_cross", "cross_tempo", 0.08, "checkpoints_s21_offside/rt_s21_s2_cross/best.pt"),
    ("rt_v2_off_s1_main",   "macro",       0.08, "checkpoints_portfolio_v2/rt_v2_off_s1_main/best.pt"),
    ("rt_s21_off_s1_main",  "macro",       0.06, "checkpoints_s21_offside/rt_s21_s1_main/best.pt"),
    ("rt_s21_off_s3_rush",  "rusher",      0.05, "checkpoints_s21_offside/rt_s21_s3_rush/best.pt"),
)

# Extra Fortress anchors & cross/rush/M4 defenders beyond pool_offside_30 + s20
EXTRA_FORTRESS_ANCHOR_SPECS: Tuple[Tuple[str, str, float, str], ...] = (
    # (name, group, relative_anchor_weight, rel_path)
    ("main_s21_offside_snap",     "macro",       0.055, "checkpoints_s21_offside/main_s21_offside.pt"),
    ("exp_farm18_cross",          "cross_tempo", 0.045, "checkpoints_portfolio_v1/pool_47/exp_farm18_cross.pt"),
    ("offside_s18_rush_defender", "rusher",      0.045, "checkpoints_portfolio_v1/pool_47/offside_s18_rush_defender.pt"),
    ("r17_s2_jugg_def",           "m4_anchor",   0.035, "checkpoints_r17_gen8/wave_b_league/r17_s2_jugg_def.pt"),
    ("r17_s4_jugg_macro",         "m4_anchor",   0.035, "checkpoints_r17_gen8/wave_b_league/r17_s4_jugg_macro.pt"),
)

# Extra boost multipliers for explicitly highlighted anchor/champion members in
# pool_offside_30 + s20 so they maintain strong protection mass in the 43% remainder
HIGHLIGHTED_ANCHOR_BOOST: Dict[str, float] = {
    "main_s16_search_v4_snap": 1.35,
    "main_s18_search_v6_snap": 1.35,
    "main_s19_search_v7_snap": 1.30,
    "main_s20_search_v8_snap": 1.30,
    "audit_s1_main_s17": 1.40,
    "r17_s3_tempo_jugg": 1.40,
    "redteam_off100_s3_rush_s20": 1.30,
    "redteam_off100_s3_rush_s18": 1.25,
}

# Step 2 Top-12 Frozen Breakers (200g mirrored @ 42k each)
TOP12_FROZEN_BREAKERS: Tuple[str, ...] = (
    "rt_v2_off_s2_cross",
    "rt_v2_off_s3_rush",
    "rt_v2_off_s1_main",
    "rt_s21_off_s2_cross",
    "rt_s21_off_s1_main",
    "rt_s21_off_s3_rush",
    "audit_s1_main_s17",
    "redteam_off100_s3_rush_s20",
    "main_s16_search_v4_snap",
    "main_s18_search_v6_snap",
    "main_s19_search_v7_snap",
    "main_s21_offside_snap",
)

CORE_MIN_DFAREF_PCT = 99.0
CORE_MIN_R13P_PCT = 98.5
CORE_MIN_M4_MEAN_PCT = 95.0
CORE_MIN_M4_WORST_PCT = 78.0


# =============================================================================
# Logging, Step Markers, and Helpers
# =============================================================================

def _log(msg: str, log_file: Optional[Path] = None) -> None:
    line = f"[{_utc_now()}][S22OffsideFortress] {msg}"
    print(line, flush=True)
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with open(log_file, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def _done_marker(log_root: Path, step_name: str) -> Path:
    return log_root / f".done_{step_name}.json"


def _mark_done(log_root: Path, step_name: str, payload: Optional[Mapping[str, Any]] = None) -> None:
    _write_json_atomic(_done_marker(log_root, step_name), {"completed_utc": _utc_now(), **(payload or {})})


def _resolve_path(path_str: str) -> Path:
    p = Path(path_str)
    if not p.is_absolute():
        p = REPO_ROOT / p
    return p.resolve()


def _format_cmd_shell(cmd: Sequence[str]) -> str:
    return " ".join(shlex.quote(str(x)) for x in cmd)


def _select_checkpoint_iterates(total_updates: int, save_every: int = DEFAULT_SAVE_EVERY) -> Tuple[int, ...]:
    """Return `(250, 300, 350)` for 350u @ save_every=50, or last <=3 saves for custom runs."""
    if total_updates == 350 and save_every == 50:
        return (250, 300, 350)
    step = max(1, int(save_every))
    saves = [u for u in range(step, total_updates + 1, step)]
    if total_updates not in saves and total_updates > 0:
        saves.append(total_updates)
    return tuple(saves[-3:]) if saves else (total_updates,)


def _redteam_iterates(redteam_updates: int) -> Tuple[int, ...]:
    saves = [u for u in range(100, redteam_updates + 1, 100)]
    if redteam_updates not in saves and redteam_updates > 0:
        saves.append(redteam_updates)
    return tuple(saves)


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
    if not pairs_list:
        return merged
    n_chunks = max(1, (len(pairs_list) + chunk_size - 1) // chunk_size)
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


# =============================================================================
# Step 0: Curate `pool_s22_offside` & Unified Targeted PFSP Prior Weights
# =============================================================================

def build_pool_s22_offside_spec(*, require_files_exist: bool = True) -> Dict[str, Any]:
    """
    Build `pool_s22_offside` combining:
      1. The 6 new Portfolio-v2 & `s21` Offside breakers pinned at exact targeted priors:
           - `rt_v2_off_s2_cross`:  0.18  (#1 priority!)
           - `rt_v2_off_s3_rush`:   0.12
           - `rt_s21_off_s2_cross`: 0.08
           - `rt_v2_off_s1_main`:   0.08
           - `rt_s21_off_s1_main`:  0.06
           - `rt_s21_off_s3_rush`:  0.05
         (exact pinned sum = 0.5700)
      2. ALL 30 of `pool_offside_30` (incl. `s16`, `s18`, `s19`, `audit_s1_main_s17`,
         `r17_s3_tempo_jugg`, etc.; ZERO Long-4-only models!)
      3. ALL 6 `s20` Offside checkpoints (`OPTIONAL_S20_OFFSIDE_SPECS`)
      4. `main_s21_offside_snap`, `exp_farm18_cross`, `offside_s18_rush_defender`,
         and M4 anchors (`r17_s2_jugg_def`, `r17_s4_jugg_macro`).

    The remaining `0.4300` budget is allocated proportionally across the 41 anchor/base
    opponents with every opponent strictly `>= PFSP_MIN_FLOOR (0.005)`, keeping the
    6 priority weights bit-exact and the total sum bit-exact `1.00000000`.
    """
    entries: Dict[str, Dict[str, Any]] = {}
    pinned_weights: Dict[str, float] = {}
    remainder_raw: Dict[str, float] = {}
    missing_files: List[str] = []

    def _register(
        nm: str,
        grp: str,
        rel_p: str,
        source_tag: str,
        *,
        pinned_w: Optional[float] = None,
        raw_w: Optional[float] = None,
    ) -> None:
        if "long4" in nm.lower() or "endurance" in nm.lower():
            raise RuntimeError(f"Forbidden Long-4-only model in pool_s22_offside: {nm}")
        if nm in entries:
            raise RuntimeError(f"Duplicate opponent in pool_s22_offside: {nm}")
        abs_p = (REPO_ROOT / rel_p).resolve()
        if require_files_exist and not abs_p.is_file():
            missing_files.append(f"{nm} -> {abs_p}")
        entries[nm] = {
            "name": nm,
            "group": grp,
            "rel_path": rel_p,
            "abs_path": str(abs_p),
            "source_tag": source_tag,
            "pinned": bool(pinned_w is not None),
        }
        if pinned_w is not None:
            pinned_weights[nm] = round(float(pinned_w), 8)
        else:
            boost = float(HIGHLIGHTED_ANCHOR_BOOST.get(nm, 1.0))
            remainder_raw[nm] = float(raw_w or 0.01) * boost

    # 1. Pinned Portfolio-v2 & s21 Offside breakers (exact 0.57 sum)
    for nm, grp, exact_w, rel_p in PRIORITY_BREAKER_SPECS:
        _register(nm, grp, rel_p, "priority_breaker", pinned_w=exact_w)

    # 2. ALL 30 of `pool_offside_30`
    for nm, grp, w_raw, rel_p, _ref_wr in POOL_OFFSIDE_30_SPECS:
        _register(nm, grp, rel_p, "pool_offside_30", raw_w=w_raw)

    # 3. ALL 6 `s20` Offside checkpoints
    for nm, grp, w_raw, rel_p in OPTIONAL_S20_OFFSIDE_SPECS:
        _register(nm, grp, rel_p, "s20_offside", raw_w=w_raw)

    # 4. Extra Fortress anchors (s21_offside, exp_farm18_cross, offside_s18_rush_defender, M4 anchors)
    for nm, grp, w_raw, rel_p in EXTRA_FORTRESS_ANCHOR_SPECS:
        _register(nm, grp, rel_p, "fortress_anchor", raw_w=w_raw)

    if missing_files:
        raise FileNotFoundError(
            f"Missing {len(missing_files)} required pool_s22_offside checkpoint(s):\n  "
            + "\n  ".join(missing_files)
        )

    # Verify Top-12 Frozen Breakers are all present in pool_s22_offside
    missing_top12 = [nm for nm in TOP12_FROZEN_BREAKERS if nm not in entries]
    if missing_top12:
        raise RuntimeError(f"Top-12 Frozen Breakers missing from pool_s22_offside: {missing_top12}")

    # Allocate exact remaining budget `1.0 - sum(pinned)` across non-pinned opponents
    # guaranteeing every non-pinned opponent >= PFSP_MIN_FLOOR (0.005).
    pinned_sum = round(sum(pinned_weights.values()), 8)
    rem_budget = round(1.0 - pinned_sum, 8)
    n_rem = len(remainder_raw)
    min_req = round(n_rem * PFSP_MIN_FLOOR, 8)
    if rem_budget <= min_req + 1e-6:
        raise RuntimeError(
            f"Remainder budget {rem_budget:.6f} insufficient for {n_rem} opponents at floor {PFSP_MIN_FLOOR}"
        )

    excess_budget = rem_budget - min_req
    raw_tot = sum(remainder_raw.values())
    rem_weights: Dict[str, float] = {}
    for nm, r_val in remainder_raw.items():
        rem_weights[nm] = round(PFSP_MIN_FLOOR + excess_budget * (r_val / raw_tot), 8)

    drift = round(rem_budget - sum(rem_weights.values()), 8)
    if abs(drift) > 0:
        # Absorb rounding drift on the largest non-pinned anchor so pinned weights stay bit-exact!
        top_anchor = max(rem_weights.keys(), key=lambda k: (rem_weights[k], k))
        rem_weights[top_anchor] = round(rem_weights[top_anchor] + drift, 8)

    weights_unified: Dict[str, float] = {}
    weights_unified.update(pinned_weights)
    weights_unified.update(rem_weights)

    pool_names = sorted(weights_unified.keys())
    weights_sorted = {nm: weights_unified[nm] for nm in pool_names}
    for nm in pool_names:
        w_val = weights_sorted[nm]
        if w_val <= 0.0:
            raise RuntimeError(f"Non-positive weight for {nm}: {w_val}")
        if w_val > PFSP_SINGLE_CAP + 1e-9:
            raise RuntimeError(f"Weight for {nm} ({w_val:.6f}) exceeds PFSP_SINGLE_CAP={PFSP_SINGLE_CAP}")
        entries[nm]["weight"] = w_val

    total_sum = round(sum(weights_sorted.values()), 8)
    if abs(total_sum - 1.0) > 1e-7:
        raise RuntimeError(f"Unified weights sum={total_sum:.10f} != 1.0")

    group_counts: Dict[str, int] = {}
    group_totals: Dict[str, float] = {}
    for nm in pool_names:
        g = entries[nm]["group"]
        group_counts[g] = group_counts.get(g, 0) + 1
        group_totals[g] = round(group_totals.get(g, 0.0) + weights_sorted[nm], 8)

    return {
        "pool_names": pool_names,
        "pool_count": len(pool_names),
        "weights": weights_sorted,
        "entries": {nm: entries[nm] for nm in pool_names},
        "priority_weights": {nm: weights_sorted[nm] for nm, _, _, _ in PRIORITY_BREAKER_SPECS},
        "priority_sum": pinned_sum,
        "remainder_sum": round(sum(rem_weights.values()), 8),
        "group_counts": group_counts,
        "group_totals": group_totals,
        "group_pcts": {g: round(100.0 * v, 4) for g, v in group_totals.items()},
        "min_weight": min(weights_sorted.values()),
        "max_weight": max(weights_sorted.values()),
        "weight_sum": total_sum,
    }


def write_and_validate_pfsp_init_json(
    pool_spec: Mapping[str, Any],
    out_path: Path,
    *,
    write_disk: bool = True,
) -> Dict[str, Any]:
    """
    Validate ONE unified `weights` dict via `rl.train_v5.load_and_validate_pfsp_init_weights`
    (`pfsp_mode="nash_adapt"`, `default_single_cap=0.22`, `regime_scoped=False`), and write
    to `out_path` when `write_disk=True`.
    """
    pool_names: List[str] = list(pool_spec["pool_names"])
    weights: Dict[str, float] = dict(pool_spec["weights"])

    payload: Dict[str, Any] = {
        "schema": "v5_pfsp_init_weights_v1_offside_fortress",
        "created_utc": _utc_now(),
        "description": (
            "Unified 8-slot Offside Fortress PFSP prior weights for s22_offside_fortress "
            "(rt_v2_off_s2_cross=0.18, rt_v2_off_s3_rush=0.12, rt_s21_off_s2_cross=0.08, "
            "rt_v2_off_s1_main=0.08, rt_s21_off_s1_main=0.06, rt_s21_off_s3_rush=0.05 + "
            "pool_offside_30 + s20 + s21_offside/cross/rush/M4 anchors; ZERO Long-4-only)."
        ),
        "regime_scoped": False,
        "pool_count": len(pool_names),
        "pool_names": pool_names,
        "meta": {
            "priority_weights": dict(pool_spec["priority_weights"]),
            "priority_sum": float(pool_spec["priority_sum"]),
            "group_counts": dict(pool_spec["group_counts"]),
            "group_pcts": dict(pool_spec["group_pcts"]),
            "single_cap": PFSP_SINGLE_CAP,
            "min_floor": PFSP_MIN_FLOOR,
            "min_explore": PFSP_MIN_EXPLORE,
        },
        "weights": weights,
    }

    validated = load_and_validate_pfsp_init_weights(
        payload,
        league_names=pool_names,
        default_single_cap=PFSP_SINGLE_CAP,
        default_regime_scoped=False,
        allow_unknown_keys=False,
        pfsp_mode="nash_adapt",
    )
    if validated["regime_scoped"]:
        raise RuntimeError("Expected unified non-regime-scoped PFSP weights (regime_scoped=False)!")
    if validated["off_weights"] or validated["long4_weights"] or validated["mm_weights"]:
        raise RuntimeError("Expected ONE unified `weights` dict without per-regime weight dicts!")
    if len(validated["weights"]) != len(pool_names):
        raise RuntimeError(f"Validated weight count {len(validated['weights'])} != pool_count {len(pool_names)}")

    if write_disk:
        _write_json_atomic(out_path, payload)
        reloaded = json.loads(out_path.read_text(encoding="utf-8"))
        load_and_validate_pfsp_init_weights(
            reloaded,
            league_names=pool_names,
            default_single_cap=PFSP_SINGLE_CAP,
            default_regime_scoped=False,
            allow_unknown_keys=False,
            pfsp_mode="nash_adapt",
        )
    return payload


# =============================================================================
# Step 1 Training CLI Builder & Strict Invariant Validator
# =============================================================================

def build_train_s22_offside_cmd(
    *,
    init_ckpt: Path,
    pool_dir: Path,
    pfsp_init_path: Path,
    save_dir: Path,
    log_file: Path,
    updates: int = DEFAULT_UPDATES,
    save_every: int = DEFAULT_SAVE_EVERY,
    seed: int = DEFAULT_SEED,
    data_dir: str = "data",
) -> List[str]:
    """
    Exact Step 1 Training CLI for `s22_offside_fortress`:
      - Warm-start: `checkpoints_s21_offside/main_s21_offside.pt`
      - 100% Offside (`data/maps/offside.toml`), `mode=35`, `N=256`, `T=256`,
        `max_ticks=42000`, `updates=350`, `save_every=50`
      - Pure RL invariants: `--sim2real --shaping 0.0 --kl-anchor-coef 0.0
        --wait1-only --disable-reserve --no-dual-selfplay` (`forbid_subbrf_farm_p2 = False`,
        NO surgical resets, NO fork archives!)
      - Unified 8-slot `nash_adapt` PFSP (`single_cap=0.22`, `min_floor=0.005`,
        `--pfsp-offside-slots 0 --pfsp-long4-slots 0`, NO `--pfsp-regime-scoped`)
      - Search v8: `12 SP + 12 PFSP = 24` Offside roots every 12u with `--search-max-per-map 12`!
    """
    return [
        PY_EXE, "-m", "rl.train_v5",
        "--data-dir", data_dir,
        "--map-paths", OFFSIDE_MAP_REL,
        "--init-ckpt", str(init_ckpt),
        "--tower-encoder-mode", "decoupled_v1",
        "--decoupled-ptr-query",
        "--legal-target-cond",
        "--map-summary-dim", "48",
        # Pure RL invariants (forbid_subbrf_farm_p2 = False, NO surgical resets, NO fork archives!)
        "--sim2real",
        "--shaping", "0.0",
        "--kl-anchor-coef", "0.0",
        "--wait1-only",
        "--disable-reserve",
        "--no-dual-selfplay",
        "--v4-league-frac", "0",
        "--allow-hash-mismatch",
        # Core PPO / Rollout schedule (350u @ 42k, save_every=50 -> u200, u250, u300, u350)
        "--mode", "35",
        "--num-envs", "256",
        "--rollout-steps", "256",
        "--ppo-epochs", "2",
        "--minibatches", "8",
        "--updates", str(int(updates)),
        "--save-every", str(int(save_every)),
        "--max-ticks", "42000",
        "--seed", str(int(seed)),
        "--lr", "3.5e-5",
        "--lr-end", "1.0e-5",
        "--critic-lr", "1.6e-4",
        "--critic-warmup-updates", "8",
        "--ent-coef", "0.0010",
        "--ent-coef-end", "0.00025",
        "--sub-ent-mult", "0.06",
        "--actor-adam-eps", "1e-7",
        "--clip-coef", "0.15",
        "--target-kl", "0.02",
        "--gamma", "1.0",
        "--gae-lambda", "0.996",
        # Unified 8-slot Offside nash_adapt PFSP (NO --pfsp-regime-scoped!)
        "--league-dir", str(pool_dir),
        "--league-frac", "0.8462",
        "--pfsp-mode", "nash_adapt",
        "--pfsp-k-sim", "8",
        "--pfsp-offside-slots", "0",
        "--pfsp-long4-slots", "0",
        "--pfsp-switch-every", "1",
        "--pfsp-nash-min-explore", str(PFSP_MIN_EXPLORE),
        "--pfsp-nash-min-floor", f"{PFSP_MIN_FLOOR:.3f}",
        "--pfsp-nash-single-cap", f"{PFSP_SINGLE_CAP:.2f}",
        "--pfsp-continuous-severity",
        "--pfsp-offside-track",
        "--pfsp-init-weights-json", str(pfsp_init_path),
        # Search v8: 12 SP + 12 PFSP = 24 Offside roots with --search-max-per-map 12!
        "--search-every", "12",
        "--search-roots", "12",
        "--search-pfsp-roots", "12",
        "--search-pfsp-offside-roots", "0",
        "--search-pfsp-long4-roots", "0",
        "--search-max-per-map", "12",
        "--search-k", "8",
        "--search-r", "8",
        "--search-h", "144",
        "--search-c-scale", "0.6",
        "--search-ptr-c-scale", "1.0",
        "--search-ptr-kl-weight", "1.2",
        "--search-distill-actor-lr", "1.1e-4",
        "--search-distill-critic-lr", "1.6e-4",
        "--search-distill-steps", "3",
        "--search-probe-ptr",
        "--force-macro-probe",
        "--save-dir", str(save_dir),
        "--run-name", "s22_offside_fortress",
        "--log-file", str(log_file),
    ]


def validate_train_cmd_invariants(
    train_cmd: Sequence[str],
    *,
    updates: int,
    save_every: int,
    seed: int,
) -> Dict[str, Any]:
    """Strictly validate every s22_offside_fortress invariant via `rl.train_v5.parse_args`."""
    if len(train_cmd) < 4 or train_cmd[1:3] != ["-m", "rl.train_v5"]:
        raise RuntimeError(f"Unexpected train_cmd header: {train_cmd[:4]}")

    ns = train_v5_parse_args(list(train_cmd[3:]))

    assert ns.map_paths == [OFFSIDE_MAP_REL], f"Expected 100% Offside map, got {ns.map_paths}"
    assert int(ns.mode) == 35, f"Expected mode=35, got {ns.mode}"
    assert int(ns.num_envs) == 256, f"Expected num_envs=256, got {ns.num_envs}"
    assert int(ns.rollout_steps) == 256, f"Expected rollout_steps=256, got {ns.rollout_steps}"
    assert int(ns.max_ticks) == 42000, f"Expected max_ticks=42000, got {ns.max_ticks}"
    assert int(ns.updates) == int(updates), f"Expected updates={updates}, got {ns.updates}"
    assert int(ns.save_every) == int(save_every), f"Expected save_every={save_every}, got {ns.save_every}"
    assert int(ns.seed) == int(seed), f"Expected seed={seed}, got {ns.seed}"

    # Pure RL invariants (explicitly verify forbid_subbrf_farm_p2 is False!)
    assert bool(ns.sim2real) is True
    assert abs(float(ns.shaping) - 0.0) < 1e-12
    assert abs(float(ns.kl_anchor_coef) - 0.0) < 1e-12
    assert bool(ns.wait1_only) is True
    assert bool(ns.disable_reserve) is True
    assert bool(ns.no_dual_selfplay) is True
    assert bool(getattr(ns, "forbid_subbrf_farm_p2", False)) is False
    for forbidden in (
        "--forbid-subbrf-farm-p2",
        "--reset-ace-p2-crater-lift",
        "--reset-critic-farm-inc-res-only",
        "--reset-critic-farm-residuals",
        "--pfsp-regime-scoped",
        "--fork-stages-json",
        "--fork-archive",
    ):
        assert forbidden not in train_cmd, f"Forbidden flag present in train_cmd: {forbidden}"

    # Unified 8-slot Offside PFSP checks
    assert str(ns.pfsp_mode) == "nash_adapt"
    assert int(ns.pfsp_k_sim) == 8
    assert int(ns.pfsp_offside_slots) == 0
    assert int(ns.pfsp_long4_slots) == 0
    assert bool(ns.pfsp_regime_scoped) is False
    assert int(ns.pfsp_switch_every) == 1
    assert int(ns.pfsp_nash_min_explore) == PFSP_MIN_EXPLORE
    assert abs(float(ns.pfsp_nash_min_floor) - PFSP_MIN_FLOOR) < 1e-9
    assert abs(float(ns.pfsp_nash_single_cap) - PFSP_SINGLE_CAP) < 1e-9
    assert bool(ns.pfsp_continuous_severity) is True
    assert bool(ns.pfsp_offside_track) is True

    # Search v8 checks: 12 SP + 12 PFSP = 24 Offside roots with --search-max-per-map 12
    assert int(ns.search_every) == 12
    assert int(ns.search_roots) == 12
    assert int(ns.search_pfsp_roots) == 12
    assert int(ns.search_pfsp_offside_roots) == 0
    assert int(ns.search_pfsp_long4_roots) == 0
    assert int(ns.search_max_per_map) == 12
    assert int(ns.search_k) == 8
    assert int(ns.search_r) == 8
    assert int(ns.search_h) == 144
    assert bool(ns.search_probe_ptr) is True
    assert bool(ns.force_macro_probe) is True

    return {
        "parsed_ok": True,
        "map_paths": list(ns.map_paths),
        "mode": int(ns.mode),
        "updates": int(ns.updates),
        "save_every": int(ns.save_every),
        "max_ticks": int(ns.max_ticks),
        "forbid_subbrf_farm_p2": bool(getattr(ns, "forbid_subbrf_farm_p2", False)),
        "pfsp_mode": str(ns.pfsp_mode),
        "pfsp_k_sim": int(ns.pfsp_k_sim),
        "pfsp_nash_single_cap": float(ns.pfsp_nash_single_cap),
        "pfsp_nash_min_floor": float(ns.pfsp_nash_min_floor),
        "pfsp_regime_scoped": bool(ns.pfsp_regime_scoped),
        "search_roots": int(ns.search_roots),
        "search_pfsp_roots": int(ns.search_pfsp_roots),
        "search_max_per_map": int(ns.search_max_per_map),
        "total_search_roots_per_round": int(ns.search_roots) + int(ns.search_pfsp_roots),
    }


# =============================================================================
# Step 3 Report Generator (`docs/s22_offside_fortress_report.md`)
# =============================================================================

def render_s22_report_md(summary: Mapping[str, Any]) -> str:
    cfg = summary["config"]
    st0 = summary["step0_setup"]
    tr = summary["step1_training"]
    s2 = summary["step2_ckpt_selection"]
    s3 = summary["step3_critic_and_hygiene"]
    s4 = summary.get("step4_mode0_redteam") or {}

    w_it = s2["selected_iterate"]
    w_rec = s2["candidates"][w_it]
    cd = s3["critic_diagnostics"]
    hyg = s3["disk_hygiene"]
    st_telem = tr.get("search_telemetry") or {}

    lines: List[str] = [
        "# Wave-3 `s22_offside_fortress` — Offside Fortress Certification Report",
        "",
        f"- **Timestamp (UTC):** `{summary['timestamp_utc']}`",
        f"- **Warm-Start Init Checkpoint:** `{cfg['init_ckpt']}`",
        f"- **Promoted Checkpoint:** `{cfg['release_ckpt']}` (selected iterate: **`{w_it}`**)",
        f"- **Summary JSON:** `{cfg['summary_json']}`",
        f"- **Optional Red-Team Executed:** `{bool(cfg['run_redteam'])}` (Portfolio v3 runs fresh 500u mode=0 red-teams)",
        "",
        "---",
        "",
        "## 1. Scientific Goal & `pool_s22_offside` Composition",
        "",
        "- **Root Cause Addressed (Portfolio v2 `HOLD_V1`):** `rt_v2_off_s2_cross` (`u500`, R13-16 cross-rush) broke through all 3 Offside route members (`s21_offside 90.0%`, `s16 82.5%`, `s18 81.5%`), and `rt_v2_off_s3_rush` reached `80.5%` vs `s21_offside`.",
        f"- **Training:** `100%` Offside (`{OFFSIDE_MAP_REL}`), `mode=35`, `N=256`, `T=256`, `max_ticks=42000`, `updates={cfg['updates']}`, `save_every={cfg['save_every']}`, `seed={cfg['seed']}`.",
        "- **Pure RL Invariants:** `--sim2real --shaping 0.0 --kl-anchor-coef 0.0 --wait1-only --disable-reserve --no-dual-selfplay`, `forbid_subbrf_farm_p2 = False`.",
        f"- **Search v8:** `every=12`, `12 SP + 12 PFSP = 24` Offside roots (`--search-max-per-map 12`), `K=8`, `R=8`, `H=144`.",
        f"- **Pool Size:** `{st0['pool_count']}` Offside opponents (`single_cap={PFSP_SINGLE_CAP}`, `min_floor={PFSP_MIN_FLOOR}`), with `{100.0 * st0['priority_sum']:.1f}%` pinned to the 6 Portfolio-v2 & `s21` Offside breakers:",
        "  - " + ", ".join(f"`{k}: {v:.2f}`" for k, v in st0["priority_weights"].items()),
        "",
        "### Step 1 Search Telemetry",
        "",
        f"- **Search Rounds:** `{st_telem.get('count', 0)}` | **Mean Roots/Round:** `{st_telem.get('mean_total_roots', 0)}` "
        f"(SP `{st_telem.get('mean_sp_roots', 0)}`, PFSP `{st_telem.get('mean_pfsp_roots', 0)}`) | **NaN Lines:** `{st_telem.get('nan_lines', -1)}`",
        f"- **Q-Spread Mean / Max:** `{st_telem.get('q_spread_mean_avg', 0)}` / `{st_telem.get('q_spread_max_overall', 0)}` | "
        f"**KL:** `{st_telem.get('kl_before_avg', 0)} -> {st_telem.get('kl_after_avg', 0)}` (`{st_telem.get('kl_reduction_pct', 0)}%`) | "
        f"**PtrKL:** `{st_telem.get('ptr_kl_before_avg', 0)} -> {st_telem.get('ptr_kl_after_avg', 0)}` (`{st_telem.get('ptr_kl_reduction_pct', 0)}%`)",
        "",
        "---",
        "",
        "## 2. Step 2 — Iterate Selection (`{u250, u300, u350}`) on Offside Full + Top-12 Frozen Breakers",
        "",
        "| Iterate | DfaRef | R13P | M2 Macro | M4 Mean | M4 Worst | M5 | `rt_v2_s2_cross` | `rt_v2_s3_rush` | Top-12 Worst WR | Top-12 Mean WR | Selected |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]

    for it_lbl, rec in s2["candidates"].items():
        off = rec["offside_full"]
        wrs = rec["top12_wrs"]
        sel_flag = "**YES**" if it_lbl == w_it else ""
        lines.append(
            f"| `{it_lbl}` | {off['dfa_ref_wr']:.2f}% | {off['r13_punisher_wr']:.2f}% | "
            f"{off['m2_10bot_macro_wr']:.2f}% | {off['m4_mean_wr']:.2f}% | {off['m4_worst_wr']:.2f}% | "
            f"{off['m5_passed_count']}/3 | {wrs['rt_v2_off_s2_cross']:.2f}% | {wrs['rt_v2_off_s3_rush']:.2f}% | "
            f"{rec['top12_worst_wr_pct']:.2f}% (`{rec['top12_worst_opp']}`) | {rec['top12_mean_wr_pct']:.2f}% | {sel_flag} |"
        )

    lines.extend([
        "",
        f"### Promoted `{w_it}` (`main_s22_offside.pt`) vs Top-12 Frozen Breakers (`200g` Mirrored @ `42k`)",
        "",
        "| Frozen Breaker | Breaker WR vs `main_s22_offside` | W-D-L | Seat Skew | Avg Round |",
        "|---|---:|---:|---:|---:|",
    ])
    for opp_nm in s2["top12_breakers"]:
        det = w_rec["top12_h2h"][opp_nm]
        lines.append(
            f"| `{opp_nm}` | **{float(det['wr_pct']):.2f}%** | `{det.get('wdl', '')}` | "
            f"{float(det.get('seat_skew_pp', 0.0)):+.2f} pp | {float(det.get('avg_round', 0.0)):.2f} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 3. Step 3 — Critic Diagnostics (`A_pre20`, `R7`) & Disk Hygiene",
        "",
        f"- **`main_s22_offside` `A_pre20` dV_net (`0-0 -> 0-1`):** `{cd['s22_offside']['a_pre20_dv']:+.6f}` (`<= 0`: **{cd['s22_offside']['a_pre20_dv'] <= 0.0}**)",
        f"- **`main_s22_offside` `R7` dV_net (`0-0 -> 0-1`):** `{cd['s22_offside']['r7_dv']:+.6f}` (`<= 0`: **{cd['s22_offside']['r7_dv'] <= 0.0}**)",
        f"- **Disk Cleanup:** pruned `{hyg['pruned_files']}` intermediate file(s) (`{hyg['pruned_gb']:.3f} GB` reclaimed); "
        f"C: free `{hyg['c_drive_free_gb_end']:.2f} GB`.",
        "",
    ])

    if s4 and not s4.get("skipped"):
        lines.extend([
            "---",
            "",
            f"## 4. Optional `{cfg['redteam_updates']}u` `mode=0` Red-Team Results",
            "",
            "| Red-Team Exploiter | Max Ticks | Best (Iter) | Paired 95% CI | `<= 50.0%` |",
            "|---|---:|---:|---|:---:|",
        ])
        for rt_nm, rt_rec in (s4.get("exploiters") or {}).items():
            ok50 = "**PASS**" if float(rt_rec["best_wr_pct"]) <= SUPERHUMAN_REDTEAM_TARGET_PCT else "MISS"
            lines.append(
                f"| `{rt_nm}` | {rt_rec['max_ticks']} | **{rt_rec['best_wr_pct']:.2f}%** (`{rt_rec['best_iterate']}`) | "
                f"`{rt_rec['best_paired_ci95_pct']}` | {ok50} |"
            )
        lines.append("")

    return "\n".join(lines)


# =============================================================================
# Main Orchestrator
# =============================================================================

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Wave-3 s22_offside_fortress Offside Fortress Training & Certification Pipeline."
    )
    ap.add_argument("--dry-run", action="store_true", help="CPU-only validation of pool_s22_offside, PFSP weights, and train_v5 CLI; exits 0 without GPU.")
    ap.add_argument("--init-ckpt", type=str, default=DEFAULT_INIT_CKPT_REL, help="Warm-start checkpoint (default: checkpoints_s21_offside/main_s21_offside.pt).")
    ap.add_argument("--updates", type=int, default=DEFAULT_UPDATES, help="Step 1 training updates (default: 350).")
    ap.add_argument("--save-every", type=int, default=DEFAULT_SAVE_EVERY, help="Step 1 checkpoint save cadence (default: 50 -> u200, u250, u300, u350).")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Base RNG seed (default: 225001).")
    ap.add_argument("--run-redteam", action="store_true", default=False, help="Optional standalone 500u mode=0 Offside red-team (default: False; Portfolio v3 runs fresh red-teams).")
    ap.add_argument("--redteam-updates", type=int, default=DEFAULT_REDTEAM_UPDATES, help="Updates for optional --run-redteam (default: 500).")
    ap.add_argument("--ckpt-root", type=str, default=DEFAULT_CKPT_ROOT_REL)
    ap.add_argument("--log-root", type=str, default=DEFAULT_LOG_ROOT_REL)
    ap.add_argument("--report-md", type=str, default=DEFAULT_REPORT_MD_REL)
    ap.add_argument("--data-dir", type=str, default="data")
    ap.add_argument("--skip-prune", action="store_true")
    ap.add_argument("--h2h-worker-json", type=str, default="")
    args = ap.parse_args(argv)

    if args.h2h_worker_json:
        return run_h2h_worker(Path(args.h2h_worker_json))

    t_campaign_start = time.perf_counter()
    ckpt_root = _resolve_path(args.ckpt_root)
    log_root = _resolve_path(args.log_root)
    report_md_path = _resolve_path(args.report_md)
    init_ckpt = _resolve_path(args.init_ckpt)

    if not init_ckpt.is_file():
        raise FileNotFoundError(f"Init checkpoint not found: {init_ckpt}")

    cross_init = _resolve_path(CROSS_INIT_REL)
    rush_init = _resolve_path(RUSH_INIT_REL)
    long4_arch = _resolve_path(LONG4_ARCHIVE_REL)
    offside_toml = _resolve_path(OFFSIDE_MAP_REL)
    for req_p in (cross_init, rush_init, long4_arch, offside_toml):
        if not req_p.is_file():
            raise FileNotFoundError(f"Required asset missing: {req_p}")
    for c_nm, (_canon, c_rel) in DIAG_REFERENCE_CKPTS.items():
        cp = _resolve_path(c_rel)
        if not cp.is_file():
            raise FileNotFoundError(f"Missing diagnostic reference checkpoint {c_nm}: {cp}")

    # =========================================================================
    # STEP 0 — Curate `pool_s22_offside`, Validate Unified PFSP Weights & CLI
    # =========================================================================
    c_free_start = _c_free_gb()
    pool_spec = build_pool_s22_offside_spec(require_files_exist=True)
    pfsp_init_path = log_root / "pfsp_init_weights_s22_offside.json"
    pool_dir = ckpt_root / "pool_s22_offside"
    train_dir = ckpt_root / "main_s22_run"
    train_log = log_root / "train_s22_offside_fortress.log"
    main_s22_release = ckpt_root / "main_s22_offside.pt"

    pfsp_payload = write_and_validate_pfsp_init_json(
        pool_spec,
        pfsp_init_path,
        write_disk=(not args.dry_run),
    )

    train_cmd = build_train_s22_offside_cmd(
        init_ckpt=init_ckpt,
        pool_dir=pool_dir,
        pfsp_init_path=pfsp_init_path,
        save_dir=train_dir,
        log_file=train_log,
        updates=int(args.updates),
        save_every=int(args.save_every),
        seed=int(args.seed),
        data_dir=args.data_dir,
    )
    cli_check = validate_train_cmd_invariants(
        train_cmd,
        updates=int(args.updates),
        save_every=int(args.save_every),
        seed=int(args.seed),
    )

    sel_iterates = _select_checkpoint_iterates(int(args.updates), int(args.save_every))

    if args.dry_run:
        # CPU-only dry-run: zero GPU usage, zero checkpoint/log writes!
        rt_dry_cmds: List[str] = []
        for rt_nm, rt_mt, rt_init, rt_dpq, rt_off in (
            ("rt_s22_s1_main", 42000, main_s22_release, True, 101),
            ("rt_s22_s2_cross", 28000, cross_init, False, 102),
            ("rt_s22_s3_rush", 28000, rush_init, False, 103),
        ):
            rcmd = build_redteam_s21_cmd(
                name=rt_nm,
                max_ticks=rt_mt,
                init_ckpt=rt_init,
                target_dir=ckpt_root / "target_route_offside",
                save_dir=ckpt_root / rt_nm,
                log_file=log_root / f"train_{rt_nm}.log",
                seed=int(args.seed) + rt_off,
                dpq_ltc=rt_dpq,
                updates=int(args.redteam_updates),
                data_dir=args.data_dir,
            )
            rns = train_v5_parse_args(rcmd[3:])
            assert int(rns.mode) == 0 and int(rns.num_envs) == 512 and int(rns.max_ticks) == rt_mt
            rt_dry_cmds.append(rt_nm)

        dry_summary = {
            "dry_run": "PASS",
            "device": "cpu_only",
            "c_free_gb": c_free_start,
            "init_ckpt": str(init_ckpt),
            "release_ckpt": str(main_s22_release),
            "pool_dir": str(pool_dir),
            "pool_s22_offside_count": pool_spec["pool_count"],
            "priority_weights": pool_spec["priority_weights"],
            "priority_sum": pool_spec["priority_sum"],
            "remainder_sum": pool_spec["remainder_sum"],
            "group_counts": pool_spec["group_counts"],
            "group_pcts": pool_spec["group_pcts"],
            "weight_sum": pool_spec["weight_sum"],
            "min_weight": pool_spec["min_weight"],
            "max_weight": pool_spec["max_weight"],
            "pfsp_single_cap": PFSP_SINGLE_CAP,
            "pfsp_min_floor": PFSP_MIN_FLOOR,
            "pfsp_validator_passed": True,
            "selection_iterates": [f"u{u}" for u in sel_iterates],
            "top12_frozen_breakers": list(TOP12_FROZEN_BREAKERS),
            "run_redteam_default": bool(args.run_redteam),
            "optional_redteam_cli_validated": sorted(rt_dry_cmds),
            "cli_invariants": cli_check,
            "summary_json": str(log_root / "summary.json"),
            "report_md": str(report_md_path),
            "train_cmd_str": _format_cmd_shell(train_cmd),
        }
        print(json.dumps(dry_summary, indent=2))
        return 0

    # Real run: create dirs & hardlink `pool_s22_offside`
    log_root.mkdir(parents=True, exist_ok=True)
    campaign_log = log_root / "campaign.log"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    pool_dir.mkdir(parents=True, exist_ok=True)

    wanted_pts = {f"{nm}.pt" for nm in pool_spec["pool_names"]}
    for old in pool_dir.glob("*.pt"):
        if old.name not in wanted_pts:
            old.unlink()
    for nm, info in pool_spec["entries"].items():
        _link_or_copy(Path(info["abs_path"]), pool_dir / f"{nm}.pt")

    actual_pool_cnt = len(list(pool_dir.glob("*.pt")))
    if actual_pool_cnt != pool_spec["pool_count"]:
        raise RuntimeError(f"Expected {pool_spec['pool_count']} hardlinked .pt files in {pool_dir}, got {actual_pool_cnt}")

    _mark_done(log_root, "step0_setup", {
        "c_free_gb": c_free_start,
        "pool_count": pool_spec["pool_count"],
        "priority_weights": pool_spec["priority_weights"],
        "pfsp_init_path": str(pfsp_init_path),
    })
    _log(
        f"Step 0 complete | C: free={c_free_start:.2f} GB | pool_s22_offside={pool_spec['pool_count']} hardlinks "
        f"(priority_sum={pool_spec['priority_sum']:.2f}: rt_v2_off_s2_cross=0.18, rt_v2_off_s3_rush=0.12) | "
        f"PFSP unified JSON validated -> {pfsp_init_path}",
        campaign_log,
    )

    offside_map = resolve_map_paths(["offside"], maps_dir=str(Path(args.data_dir) / "maps"))
    rt_iterates = _redteam_iterates(int(args.redteam_updates))

    # =========================================================================
    # STEP 1 — Train `s22_offside_fortress` (100% Offside, mode=35, 350u @ 42k)
    # =========================================================================
    train_meta_path = log_root / "step1_train_meta.json"
    if _done_marker(log_root, "step1_train").is_file() and train_meta_path.is_file():
        step1_meta = json.loads(train_meta_path.read_text(encoding="utf-8"))
    else:
        _log(
            f"=== STEP 1: Training s22_offside_fortress ({args.updates}u, save_every={args.save_every}, "
            f"100% Offside, mode=35, max_ticks=42000, warm-start={init_ckpt.name}, "
            f"Search v8 12+12=24 roots max_per_map=12) ===",
            campaign_log,
        )
        t_wall = _run_cmd(train_cmd, label="train:s22_offside_fortress")
        search_telem = parse_s21_search_telemetry(train_log, metrics_jsonl=train_dir / "train_metrics.jsonl")
        if search_telem["nan_lines"] != 0:
            raise RuntimeError(f"Non-zero NaN lines ({search_telem['nan_lines']}) detected in {train_log}!")
        step1_meta = {
            "updates": int(args.updates),
            "save_every": int(args.save_every),
            "seed": int(args.seed),
            "wall_s": round(t_wall, 2),
            "completed_utc": _utc_now(),
            "init_ckpt": str(init_ckpt),
            "train_dir": str(train_dir),
            "log_file": str(train_log),
            "train_cmd": train_cmd,
            "search_telemetry": search_telem,
        }
        _write_json_atomic(train_meta_path, step1_meta)
        _mark_done(log_root, "step1_train", {"wall_s": step1_meta["wall_s"], "search_rounds": search_telem["count"]})

    st_t = step1_meta.get("search_telemetry") or {}
    _log(
        f"Step 1 complete: wall={step1_meta.get('wall_s')}s | search_rounds={st_t.get('count')} "
        f"(mean roots={st_t.get('mean_total_roots')}) | Q_spread={st_t.get('q_spread_mean_avg')} | "
        f"KL={st_t.get('kl_before_avg')}->{st_t.get('kl_after_avg')} | NaNs={st_t.get('nan_lines')}",
        campaign_log,
    )

    # =========================================================================
    # STEP 2 — Iterate Selection (`{u250, u300, u350}`): Offside Full
    #          + Top-12 Frozen Breakers (`200g` Mirrored @ `42k`) -> Promote!
    # =========================================================================
    step2_path = log_root / "step2_ckpt_selection.json"
    canonical_off_json = log_root / "eval_offside_full_main_s22_offside.json"
    if _done_marker(log_root, "step2_ckpt_select").is_file() and step2_path.is_file() and main_s22_release.is_file():
        step2_sel = json.loads(step2_path.read_text(encoding="utf-8"))
    else:
        _log(
            f"=== STEP 2: Iterate Selection across {['u'+str(u) for u in sel_iterates]} "
            f"(Offside Full + Top-12 Frozen Breakers @ 200g mirrored 42k) ===",
            campaign_log,
        )
        top12_names = list(TOP12_FROZEN_BREAKERS)
        top12_roles = classify_attackers_by_role(top12_names)
        top12_rushers = {top12_names[i] for i in top12_roles["rusher_cols"]}

        cand_records: Dict[str, Dict[str, Any]] = {}
        iter_ckpts: Dict[str, Path] = {}
        h2h_pairs_s2: List[Dict[str, Any]] = []

        for idx_u, u in enumerate(sel_iterates):
            it_lbl = f"u{u}"
            ck_p = train_dir / f"ckpt_u{u}.pt"
            if not ck_p.is_file() and u == int(args.updates) and (train_dir / "latest.pt").is_file():
                ck_p = train_dir / "latest.pt"
            if not ck_p.is_file():
                raise FileNotFoundError(f"Missing Step 1 iterate checkpoint for {it_lbl}: {ck_p}")
            iter_ckpts[it_lbl] = ck_p

            off_json_p = log_root / f"eval_offside_full_{it_lbl}.json"
            if not off_json_p.is_file():
                _run_cmd(
                    [
                        PY_EXE, str(REPO_ROOT / "scripts" / "eval_offside_farm_suite.py"),
                        "--ckpt", str(ck_p),
                        "--tier", "full",
                        "--max-ticks", "28000",
                        "--data-dir", args.data_dir,
                        "--seed", str(int(args.seed) + 200 + idx_u * 10),
                        "--out-json", str(off_json_p),
                        "--out-md", str(log_root / f"eval_offside_full_{it_lbl}.md"),
                    ],
                    log_path=log_root / f"eval_offside_full_{it_lbl}.log",
                    label=f"offside_full:{it_lbl}",
                )
            off_raw = json.loads(off_json_p.read_text(encoding="utf-8"))
            off_sum = _extract_offside_details(off_raw)
            m4_matches = (((off_raw.get("modules") or {}).get("m4_v5_gauntlet") or {}).get("matches") or {})
            m4_by_lbl = (
                {str(m.get("label", m.get("opponent", ""))): m for m in m4_matches}
                if isinstance(m4_matches, list) else dict(m4_matches)
            )
            off_sum["m4_per_opponent"] = {
                lbl: float(rec.get("score_pct", rec.get("wr_pct", 0.0)))
                for lbl, rec in m4_by_lbl.items()
            }
            tj_rec = m4_by_lbl.get("r17_s3_tempo_jugg") or {}
            off_sum["r17_s3_tempo_jugg_wr"] = float(tj_rec.get("score_pct", tj_rec.get("wr_pct", 0.0)))
            cand_records[it_lbl] = {
                "ckpt": str(ck_p),
                "offside_full_json": str(off_json_p),
                "offside_full": off_sum,
            }
            for j, opp_nm in enumerate(top12_names):
                h2h_pairs_s2.append({
                    "label": f"{it_lbl}__{opp_nm}",
                    "ckpt_a": str(pool_spec["entries"][opp_nm]["abs_path"]),
                    "ckpt_b": str(ck_p),
                    "map_paths": list(offside_map),
                    "n_games": 200,
                    "batch_size": 100,
                    "max_ticks": 42000,
                    "seed": int(args.seed) + 300 + idx_u * 50 + j,
                })

        top12_h2h_all = run_h2h_chunked(
            h2h_pairs_s2, work_dir=log_root / "h2h", tag="step2_top12_select",
            data_dir=args.data_dir, log_file=campaign_log,
        )

        for it_lbl in cand_records:
            opp_wrs = {opp_nm: round(float(top12_h2h_all[f"{it_lbl}__{opp_nm}"]["wr_pct"]), 2) for opp_nm in top12_names}
            opp_det = {opp_nm: top12_h2h_all[f"{it_lbl}__{opp_nm}"] for opp_nm in top12_names}
            worst_opp = max(opp_wrs, key=lambda k: opp_wrs[k])
            rush_wrs = {k: v for k, v in opp_wrs.items() if k in top12_rushers}
            worst_rush = max(rush_wrs, key=lambda k: rush_wrs[k]) if rush_wrs else worst_opp
            v2_cr_max = max(float(opp_wrs["rt_v2_off_s2_cross"]), float(opp_wrs["rt_v2_off_s3_rush"]))
            cand_records[it_lbl].update({
                "top12_wrs": opp_wrs,
                "top12_h2h": opp_det,
                "top12_worst_opp": worst_opp,
                "top12_worst_wr_pct": float(opp_wrs[worst_opp]),
                "top12_worst_rusher": worst_rush,
                "top12_worst_rusher_wr_pct": float(rush_wrs[worst_rush]) if rush_wrs else float(opp_wrs[worst_opp]),
                "v2_cross_rush_max_wr_pct": v2_cr_max,
                "top12_mean_wr_pct": round(sum(opp_wrs.values()) / max(len(opp_wrs), 1), 2),
            })

        def _rank_key(it_lbl: str) -> Tuple[int, int, float, float, float, float]:
            rec = cand_records[it_lbl]
            off = rec["offside_full"]
            core_strict = int(
                float(off["dfa_ref_wr"]) >= CORE_MIN_DFAREF_PCT
                and float(off["r13_punisher_wr"]) >= CORE_MIN_R13P_PCT
                and float(off["m4_mean_wr"]) >= CORE_MIN_M4_MEAN_PCT
                and float(off["m4_worst_wr"]) >= CORE_MIN_M4_WORST_PCT
                and bool(off["m5_all_3_pass"])
            )
            core_base = int(
                float(off["dfa_ref_wr"]) >= 98.0
                and float(off["r13_punisher_wr"]) >= 97.0
                and float(off["m4_worst_wr"]) >= 75.0
                and bool(off["m5_all_3_pass"])
            )
            return (
                -core_strict,
                -core_base,
                float(rec["top12_worst_wr_pct"]),
                float(rec["v2_cross_rush_max_wr_pct"]),
                float(rec["top12_mean_wr_pct"]),
                -float(off["m4_mean_wr"]),
            )

        winner_it = min(cand_records.keys(), key=_rank_key)
        shutil.copy2(iter_ckpts[winner_it], main_s22_release)
        shutil.copy2(Path(cand_records[winner_it]["offside_full_json"]), canonical_off_json)

        step2_sel = {
            "evaluated_iterates": list(cand_records.keys()),
            "top12_breakers": top12_names,
            "candidates": cand_records,
            "selected_iterate": winner_it,
            "selected_source_ckpt": str(iter_ckpts[winner_it]),
            "promoted_ckpt": str(main_s22_release),
            "selected_offside_full_json": str(canonical_off_json),
            "selected_offside_full": cand_records[winner_it]["offside_full"],
            "s22_offside_wrs": dict(cand_records[winner_it]["top12_wrs"]),
        }
        _write_json_atomic(step2_path, step2_sel)
        _mark_done(log_root, "step2_ckpt_select", {
            "selected_iterate": winner_it,
            "promoted_ckpt": str(main_s22_release),
            "top12_worst_wr_pct": cand_records[winner_it]["top12_worst_wr_pct"],
            "rt_v2_off_s2_cross_wr_pct": cand_records[winner_it]["top12_wrs"]["rt_v2_off_s2_cross"],
            "rt_v2_off_s3_rush_wr_pct": cand_records[winner_it]["top12_wrs"]["rt_v2_off_s3_rush"],
        })

    w_it = step2_sel["selected_iterate"]
    w_off = step2_sel["selected_offside_full"]
    w_top12 = step2_sel["candidates"][w_it]
    _log(
        f"Step 2 complete: PROMOTED `{w_it}` -> {main_s22_release} | "
        f"DfaRef={w_off['dfa_ref_wr']:.2f}%, R13P={w_off['r13_punisher_wr']:.2f}%, "
        f"M4={w_off['m4_mean_wr']:.2f}% (worst={w_off['m4_worst_wr']:.2f}%), M5={w_off['m5_passed_count']}/3 | "
        f"rt_v2_s2_cross={w_top12['top12_wrs']['rt_v2_off_s2_cross']:.2f}%, "
        f"rt_v2_s3_rush={w_top12['top12_wrs']['rt_v2_off_s3_rush']:.2f}%, "
        f"Top-12 worst={w_top12['top12_worst_wr_pct']:.2f}% ({w_top12['top12_worst_opp']})",
        campaign_log,
    )

    # =========================================================================
    # STEP 3A — Critic Diagnostics (`A_pre20`, `R7`)
    # =========================================================================
    diag_critic_path = log_root / "diagnostics_critic.json"
    if not _done_marker(log_root, "step3a_critic_diag").is_file() or not diag_critic_path.is_file():
        _log("=== STEP 3A: Critic Diagnostics (`A_pre20`, `R7`) for main_s22_offside + references ===", campaign_log)
        diag_job = log_root / "diag_critic_job.json"
        ckpts_diag: Dict[str, str] = {"main_s22_offside": str(main_s22_release)}
        for _k, (canon_nm, rel_p) in DIAG_REFERENCE_CKPTS.items():
            ckpts_diag[canon_nm] = str(_resolve_path(rel_p))
        _write_json_atomic(diag_job, {
            "data_dir": args.data_dir,
            "long4_archive": LONG4_ARCHIVE_REL,
            "out_json": str(diag_critic_path),
            "checkpoints": ckpts_diag,
        })
        _run_cmd(
            [PY_EXE, str(REPO_ROOT / "scripts" / "run_phase2_search_ab.py"), "--diag-worker-json", str(diag_job)],
            log_path=log_root / "diagnostics_critic.log",
            label="diagnostics:critic_s22",
        )
        _mark_done(log_root, "step3a_critic_diag", {"out_json": str(diag_critic_path)})

    diag_critic_raw = json.loads(diag_critic_path.read_text(encoding="utf-8"))
    critic_by_def: Dict[str, Dict[str, float]] = {}
    all_diag_map: Dict[str, str] = {"s22_offside": "main_s22_offside", "s22": "main_s22_offside"}
    for k_d, (canon_nm, _rel_p) in DIAG_REFERENCE_CKPTS.items():
        all_diag_map[k_d] = canon_nm
    for d_key, canon_nm in all_diag_map.items():
        a_pre20_val = float(
            diag_critic_raw["check1_critic_dv_offside"]["models"][canon_nm]["farm_00_to_01"]["dV_net"]["mean"]
        )
        r7_val = float(
            diag_critic_raw["check1b_offside_r7_x0_to_x1_dv"]["r7_00_to_01"]["models"][canon_nm]["dV_net"]["mean"]
        )
        critic_by_def[d_key] = {
            "a_pre20_dv": round(a_pre20_val, 6),
            "r7_dv": round(r7_val, 6),
        }

    # =========================================================================
    # OPTIONAL STEP 3B — Standalone `500u` `mode=0` Red-Team (`--run-redteam`)
    # =========================================================================
    step4_rt: Dict[str, Any] = {
        "skipped": True,
        "reason": "Deferred to Portfolio v3 fresh 500u mode=0 Offside red-team (--run-redteam=False).",
        "target_route_weights": {"s22_offside": 1.0},
        "exploiters": {},
    }
    target_route_dir = ckpt_root / "target_route_offside"
    if args.run_redteam:
        step4_path = log_root / "step4_mode0_redteam.json"
        if _done_marker(log_root, "step4_redteam").is_file() and step4_path.is_file():
            step4_rt = json.loads(step4_path.read_text(encoding="utf-8"))
        else:
            _log(
                f"=== OPTIONAL RED-TEAM: {args.redteam_updates}u mode=0 (512/512) vs main_s22_offside ===",
                campaign_log,
            )
            target_route_dir.mkdir(parents=True, exist_ok=True)
            for old in target_route_dir.glob("*.pt"):
                if old.name != "main_s22_offside.pt":
                    old.unlink()
            _link_or_copy(main_s22_release, target_route_dir / "main_s22_offside.pt")

            rt_specs = (
                {"name": "rt_s22_s1_main", "max_ticks": 42000, "init_ckpt": main_s22_release, "dpq_ltc": True, "seed": int(args.seed) + 5001},
                {"name": "rt_s22_s2_cross", "max_ticks": 28000, "init_ckpt": cross_init, "dpq_ltc": False, "seed": int(args.seed) + 5002},
                {"name": "rt_s22_s3_rush", "max_ticks": 28000, "init_ckpt": rush_init, "dpq_ltc": False, "seed": int(args.seed) + 5003},
            )
            rt_results: Dict[str, Any] = {}
            for r_i, sp in enumerate(rt_specs):
                nm = sp["name"]
                rt_dir = ckpt_root / nm
                rt_log = log_root / f"train_{nm}.log"
                rt_eval_p = log_root / f"eval_{nm}.json"
                best_pt = rt_dir / "best.pt"
                final_pt = rt_dir / f"ckpt_u{args.redteam_updates}.pt"
                train_wall_s = 0.0
                if not best_pt.is_file() and not final_pt.is_file() and not (rt_dir / "latest.pt").is_file():
                    cmd = build_redteam_s21_cmd(
                        name=nm,
                        max_ticks=int(sp["max_ticks"]),
                        init_ckpt=sp["init_ckpt"],
                        target_dir=target_route_dir,
                        save_dir=rt_dir,
                        log_file=rt_log,
                        seed=int(sp["seed"]),
                        dpq_ltc=bool(sp["dpq_ltc"]),
                        updates=int(args.redteam_updates),
                        pfsp_mode="uniform",
                        pfsp_k_sim=1,
                        pfsp_init_weights_json=None,
                        data_dir=args.data_dir,
                    )
                    train_wall_s = _run_cmd(cmd, label=f"redteam:{nm}:{args.redteam_updates}u")

                if not rt_eval_p.is_file() or not best_pt.is_file():
                    eval_pairs: List[Dict[str, Any]] = []
                    iter_paths_rt: Dict[str, Path] = {}
                    for u in rt_iterates:
                        p_u = rt_dir / f"ckpt_u{u}.pt"
                        if not p_u.is_file() and u == int(args.redteam_updates) and (rt_dir / "latest.pt").is_file():
                            p_u = rt_dir / "latest.pt"
                        if not p_u.is_file():
                            raise FileNotFoundError(f"Missing red-team iterate for {nm}: {p_u}")
                        iter_paths_rt[f"u{u}"] = p_u
                        eval_pairs.append({
                            "label": f"{nm}:u{u}__vs__s22_offside",
                            "ckpt_a": str(p_u),
                            "ckpt_b": str(main_s22_release),
                            "map_paths": list(offside_map),
                            "n_games": 200,
                            "batch_size": 100,
                            "max_ticks": int(sp["max_ticks"]),
                            "seed": int(args.seed) + 6000 + r_i * 200 + (u // 100) * 10,
                        })
                    h2h_rt = run_h2h_chunked(
                        eval_pairs, work_dir=log_root / "h2h", tag=f"rt_{nm}",
                        data_dir=args.data_dir, log_file=campaign_log,
                    )
                    iter_map = {
                        f"u{u}": combine_weighted_h2h({"s22_offside": h2h_rt[f"{nm}:u{u}__vs__s22_offside"]}, {"s22_offside": 1.0})
                        for u in rt_iterates
                    }
                    best_it = max(iter_map, key=lambda k: float(iter_map[k]["wr_pct"]))
                    shutil.copy2(iter_paths_rt[best_it], best_pt)
                    rec = {
                        "name": nm,
                        "mode": 0,
                        "updates": int(args.redteam_updates),
                        "max_ticks": int(sp["max_ticks"]),
                        "init_ckpt": str(sp["init_ckpt"]),
                        "seed": int(sp["seed"]),
                        "target_route_weights": {"s22_offside": 1.0},
                        "train_wall_s": round(train_wall_s, 2),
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
                        "passed_superhuman_le_50": bool(float(iter_map[best_it]["wr_pct"]) <= SUPERHUMAN_REDTEAM_TARGET_PCT),
                        "passed_dual_layer_le_68": bool(float(iter_map[best_it]["wr_pct"]) <= DUAL_LAYER_REDTEAM_CAP_PCT),
                    }
                    _write_json_atomic(rt_eval_p, rec)
                rt_results[nm] = json.loads(rt_eval_p.read_text(encoding="utf-8"))

            worst_rt_nm = max(rt_results, key=lambda k: float(rt_results[k]["best_wr_pct"]))
            worst_rt_wr = float(rt_results[worst_rt_nm]["best_wr_pct"])
            step4_rt = {
                "skipped": False,
                "target_route_weights": {"s22_offside": 1.0},
                "redteam_updates": int(args.redteam_updates),
                "exploiters": rt_results,
                "worst_redteam_name": worst_rt_nm,
                "worst_redteam_wr_pct": worst_rt_wr,
                "superhuman_all_le_50_passed": bool(worst_rt_wr <= SUPERHUMAN_REDTEAM_TARGET_PCT),
                "dual_layer_all_le_68_passed": bool(worst_rt_wr <= DUAL_LAYER_REDTEAM_CAP_PCT),
            }
            _write_json_atomic(step4_path, step4_rt)
            _mark_done(log_root, "step4_redteam", {"worst_redteam_wr_pct": worst_rt_wr})

    # =========================================================================
    # STEP 3C — Disk Cleanup, Schema-Compatible `summary.json`, & Report MD
    # =========================================================================
    pruned_files, pruned_bytes = 0, 0
    if not args.skip_prune:
        if target_route_dir.is_dir():
            for f in target_route_dir.rglob("*"):
                if f.is_file():
                    pruned_files += 1
                    pruned_bytes += f.stat().st_size
            shutil.rmtree(target_route_dir, ignore_errors=True)
        if train_dir.is_dir() and main_s22_release.is_file():
            for pat in ("ckpt_u*.pt", "latest.pt"):
                for f in train_dir.glob(pat):
                    pruned_files += 1
                    pruned_bytes += f.stat().st_size
                    f.unlink()
        for sd in sorted(ckpt_root.glob("rt_s22_*")):
            if sd.is_dir() and (sd / "best.pt").is_file():
                for pat in ("ckpt_u*.pt", "latest.pt"):
                    for f in sd.glob(pat):
                        pruned_files += 1
                        pruned_bytes += f.stat().st_size
                        f.unlink()

    c_free_end = _c_free_gb()
    total_wall_s = round(time.perf_counter() - t_campaign_start, 2)
    summary_path = log_root / "summary.json"

    critic_hygiene_block = {
        "critic_diagnostics_json": str(diag_critic_path),
        "critic_diagnostics": critic_by_def,
        "a_pre20_passed": bool(critic_by_def["s22_offside"]["a_pre20_dv"] <= 0.0),
        "r7_passed": bool(critic_by_def["s22_offside"]["r7_dv"] <= 0.0),
        "disk_hygiene": {
            "pruned_files": pruned_files,
            "pruned_gb": round(pruned_bytes / (1024 ** 3), 3),
            "c_drive_free_gb_start": c_free_start,
            "c_drive_free_gb_end": c_free_end,
            "retained_artifacts": [
                str(main_s22_release),
                str(pool_dir),
                *(
                    [str(ckpt_root / nm / "best.pt") for nm in ("rt_s22_s1_main", "rt_s22_s2_cross", "rt_s22_s3_rush") if (ckpt_root / nm / "best.pt").is_file()]
                ),
            ],
        },
    }

    summary: Dict[str, Any] = {
        "schema": "v5_s22_offside_fortress_certification_v1",
        "timestamp_utc": _utc_now(),
        "total_wall_s": total_wall_s,
        "config": {
            "init_ckpt": str(init_ckpt),
            "release_ckpt": str(main_s22_release),
            "updates": int(args.updates),
            "save_every": int(args.save_every),
            "seed": int(args.seed),
            "run_redteam": bool(args.run_redteam),
            "redteam_updates": int(args.redteam_updates),
            "summary_json": str(summary_path),
            "report_md": str(report_md_path),
        },
        "step0_setup": {
            "c_free_gb_start": c_free_start,
            "pool_dir": str(pool_dir),
            "pool_count": pool_spec["pool_count"],
            "pool_names": pool_spec["pool_names"],
            "priority_weights": pool_spec["priority_weights"],
            "priority_sum": pool_spec["priority_sum"],
            "group_counts": pool_spec["group_counts"],
            "group_pcts": pool_spec["group_pcts"],
            "pfsp_init_path": str(pfsp_init_path),
            "pfsp_weights": pfsp_payload["weights"],
        },
        "step1_training": step1_meta,
        "step2_ckpt_selection": step2_sel,
        "step3_critic_and_hygiene": critic_hygiene_block,
        # Schema-compatible mirrors for `run_portfolio_v2_certification.py`
        "step3_matrix_and_lp": {
            "s22_offside_wrs": dict(step2_sel["s22_offside_wrs"]),
        },
        "step4_mode0_redteam": step4_rt,
        "step5_critic_and_hygiene": critic_hygiene_block,
    }
    _write_json_atomic(summary_path, summary)

    report_md_path.parent.mkdir(parents=True, exist_ok=True)
    report_md_path.write_text(render_s22_report_md(summary), encoding="utf-8")
    _mark_done(log_root, "step3_report_cleanup", {
        "summary_json": str(summary_path),
        "report_md": str(report_md_path),
        "pruned_files": pruned_files,
    })
    _log(
        f"=== S22 OFFSIDE FORTRESS COMPLETE === wall={total_wall_s:.1f}s | "
        f"promoted={main_s22_release} ({w_it}) | "
        f"rt_v2_s2_cross={w_top12['top12_wrs']['rt_v2_off_s2_cross']:.2f}% | "
        f"rt_v2_s3_rush={w_top12['top12_wrs']['rt_v2_off_s3_rush']:.2f}% | "
        f"A_pre20={critic_by_def['s22_offside']['a_pre20_dv']:+.6f} "
        f"R7={critic_by_def['s22_offside']['r7_dv']:+.6f} | "
        f"summary={summary_path} | report={report_md_path}",
        campaign_log,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
