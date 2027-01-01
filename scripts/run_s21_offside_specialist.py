"""
Wave-2 Offside Specialist (`s21_offside_specialist`) Training & Superhuman
Certification Orchestrator (`scripts/run_s21_offside_specialist.py`).

Implements Track B's Grandmaster `s21_offside_specialist` blueprint with
resumable `.done_*.json` step markers and full CPU-only `--dry-run` validation:

  - Step 0: Curate `pool_offside_30` (30 hand-picked Offside threats:
            Group A Macro 54.0%, Group B Rushers 31.5%, Group C Cross/Tempo
            incl. `r17_s3_tempo_jugg` 14.5%; ZERO Long-4-only models, ZERO
            sub-15% weak relics; optional `--include-s20` appends any existing
            `s20` Offside audit/redteam checkpoints while preserving the exact
            54.0% / 31.5% / 14.5% group split), write ONE unified `weights`
            dict into `logs/s21_offside_specialist/pfsp_init_weights_s21_offside.json`,
            validate strictly via `rl.train_v5.load_and_validate_pfsp_init_weights(...,
            pfsp_mode="nash_adapt")`, and hardlink into
            `checkpoints_s21_offside/pool_offside_30/`.
  - Step 1: Pure-RL 100% Offside training (`mode=35`, `N=256`, `T=256`,
            `max_ticks=42000`, `500u`, `save_every=100`, unified 8-slot
            `nash_adapt` PFSP with `--pfsp-offside-slots 0 --pfsp-long4-slots 0`,
            NO `--pfsp-regime-scoped`, Search `12 SP + 12 PFSP = 24` Offside roots
            with CRITICAL `--search-max-per-map 12`).
  - Step 2: Checkpoint selection across `{u300, u400, u500}` on `Offside Full`
            (`9,800g`) + `200g` mirrored @ `42k` vs Top-10 Offside threats ->
            promote winner to `checkpoints_s21_offside/main_s21_offside.pt`.
  - Step 3: Critic diagnostics (`A_pre20`, `R7`) + full `50+`-opponent frozen
            Offside matrix (`100-200g` mirrored @ `42k`), then invoke
            `solve_route_minimax_lp` (`scripts/build_portfolio_v2.py`) to
            compare **solo `s21 (1.0)`** vs **2-model minimax `{s21, s16}`**
            vs **`{s21, s16, s18, s19}`** constrained to `A_pre20 <= 0`,
            `R7 <= 0`, `DfaRef >= 99.5%`, `M4 >= 96%`, `worst_rusher <= 38%`.
  - Step 4: True Superhuman `500u` `mode=0` (`512/512`, ZERO bots!) Red-Team
            attacking the winning Offside route:
              * `rt_s21_s1_main`  (`500u`, `max_ticks=42000`, init `s21`)
              * `rt_s21_s2_cross` (`500u`, `max_ticks=28000`, init `exp_farm18_cross`)
              * `rt_s21_s3_rush`  (`500u`, `max_ticks=28000`, init `offside_s18_rush_defender`)
            Evaluates `{u100..u500}` at `200g` mirrored per active defender ->
            superhuman target `<= 50.0%`.
  - Step 5: Critic diagnostics (`A_pre20`, `R7`) verification, disk cleanup
            (keeping `main_s21_offside.pt` + `rt_s21_*/best.pt` + `pool_offside_30/`),
            `logs/s21_offside_specialist/summary.json`, and
            `docs/s21_offside_specialist_report.md`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shlex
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

from rl.map_partitions import resolve_map_paths
from rl.train_v5 import (
    compute_pfsp_probs_with_mix,
    load_and_validate_pfsp_init_weights,
    parse_args as train_v5_parse_args,
)
from scripts.build_portfolio_v2 import (
    classify_attackers_by_role,
    matrix_dict_to_array,
    solve_route_minimax_lp,
)
from scripts.run_phase2_search_ab import (
    _extract_offside_details,
    count_nan_lines,
)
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

PY_EXE = sys.executable

# =============================================================================
# Canonical Constants & Source Paths
# =============================================================================

DEFAULT_INIT_CKPT_REL = "checkpoints_phase2_v7/main_s19_search_v7.pt"
DEFAULT_CKPT_ROOT_REL = "checkpoints_s21_offside"
DEFAULT_LOG_ROOT_REL = "logs/s21_offside_specialist"
DEFAULT_REPORT_MD_REL = "docs/s21_offside_specialist_report.md"

DEFAULT_UPDATES = 500
DEFAULT_SEED = 223001
DEFAULT_REDTEAM_UPDATES = 500

PFSP_SINGLE_CAP = 0.16
PFSP_MIN_FLOOR = 0.010
PFSP_MIN_EXPLORE = 20

GROUP_BUDGETS: Dict[str, float] = {
    "macro": 0.540,
    "rusher": 0.315,
    "cross_tempo": 0.145,
}

# Reference champions for Step 3 Offside Minimax LP comparison
REFERENCE_CHAMPIONS: Dict[str, str] = {
    "s16": "checkpoints_phase2_v4/main_s16_search_v4.pt",
    "s18": "checkpoints_phase2_v6/main_s18_search_v6.pt",
    "s19": "checkpoints_phase2_v7/main_s19_search_v7.pt",
}
REFERENCE_CANONICAL_NAMES: Dict[str, str] = {
    "s21": "main_s21_offside",
    "s16": "main_s16_search_v4",
    "s18": "main_s18_search_v6",
    "s19": "main_s19_search_v7",
}
REFERENCE_SUMMARY_JSONS: Dict[str, str] = {
    "s16": "logs/phase2_search_v4/summary.json",
    "s18": "logs/phase2_search_v6/summary.json",
    "s19": "logs/phase2_search_v7/summary.json",
}
PORTFOLIO_V1_SUMMARY_REL = "logs/portfolio_v1/summary.json"
POOL_47_SRC_REL = "checkpoints_portfolio_v1/pool_47"

CROSS_INIT_REL = "checkpoints_offside_farm_s18/exp_farm18_cross/latest.pt"
RUSH_INIT_REL = "checkpoints_offside_farm_s18/offside_s18_rush_defender/ckpt_u500.pt"

# =============================================================================
# Curated `pool_offside_30` (EXACT 30 Opponents, 54.0% / 31.5% / 14.5% = 1.000)
#   - ZERO Long-4-only models (no long4_endurance / redteam_long4_endurance_*)
#   - ZERO sub-15% weak relics (every member has historical Offside max WR >= 19.5%)
#   - Includes Portfolio v1's 3 fresh mode=0 Offside red-team exploiters
#     (`rt_off_s1_main`, `rt_off_s3_rush`, `rt_off_s2_cross`) + `r17_s3_tempo_jugg`!
# =============================================================================

POOL_OFFSIDE_30_SPECS: Tuple[Tuple[str, str, float, str, float], ...] = (
    # (name, group, prior_weight, rel_path, ref_max_offside_wr_pct)
    # --- Group A: Macro (15 opponents, exact sum = 0.540 = 54.0%) ---
    ("audit_s1_main_s14",       "macro",       0.055, "checkpoints_portfolio_v1/pool_47/audit_s1_main_s14.pt",       64.50),
    ("main_s17_search_v5_snap", "macro",       0.055, "checkpoints_portfolio_v1/pool_47/main_s17_search_v5_snap.pt", 61.00),
    ("rt_off_s1_main",          "macro",       0.055, "checkpoints_portfolio_v1/rt_off_s1_main/best.pt",             66.50),
    ("main_s18_search_v6_snap", "macro",       0.050, "checkpoints_portfolio_v1/pool_47/main_s18_search_v6_snap.pt", 71.00),
    ("main_s15_search_v3_snap", "macro",       0.045, "checkpoints_portfolio_v1/pool_47/main_s15_search_v3_snap.pt", 60.00),
    ("main_s16_search_v4_snap", "macro",       0.045, "checkpoints_portfolio_v1/pool_47/main_s16_search_v4_snap.pt", 59.50),
    ("audit_s1_main_s15",       "macro",       0.045, "checkpoints_portfolio_v1/pool_47/audit_s1_main_s15.pt",       68.00),
    ("audit_s1_main_s19",       "macro",       0.040, "checkpoints_portfolio_v1/pool_47/audit_s1_main_s19.pt",       69.00),
    ("audit_s1_main_s18",       "macro",       0.030, "checkpoints_portfolio_v1/pool_47/audit_s1_main_s18.pt",       50.00),
    ("audit_s1_main_s17",       "macro",       0.030, "checkpoints_portfolio_v1/pool_47/audit_s1_main_s17.pt",       53.00),
    ("main_s19_search_v7_snap", "macro",       0.025, "checkpoints_portfolio_v1/pool_47/main_s19_search_v7_snap.pt", 50.00),
    ("main_s14_search_v2_snap", "macro",       0.020, "checkpoints_portfolio_v1/pool_47/main_s14_search_v2_snap.pt", 45.00),
    ("exp_farm18_self",         "macro",       0.015, "checkpoints_portfolio_v1/pool_47/exp_farm18_self.pt",         43.00),
    ("exp_main_c13",            "macro",       0.015, "checkpoints_portfolio_v1/pool_47/exp_main_c13.pt",            43.00),
    ("arm_b_search_v1",         "macro",       0.015, "checkpoints_portfolio_v1/pool_47/arm_b_search_v1.pt",         34.00),
    # --- Group B: Rushers (9 opponents, exact sum = 0.315 = 31.5%) ---
    ("redteam_off100_s3_rush_s18", "rusher",   0.055, "checkpoints_portfolio_v1/pool_47/redteam_off100_s3_rush_s18.pt", 83.00),
    ("off100_s3_rush",             "rusher",   0.050, "checkpoints_portfolio_v1/pool_47/off100_s3_rush.pt",             66.00),
    ("rt_off_s3_rush",             "rusher",   0.050, "checkpoints_portfolio_v1/rt_off_s3_rush/best.pt",                59.50),
    ("audit_s3_rush_s16",          "rusher",   0.040, "checkpoints_portfolio_v1/pool_47/audit_s3_rush_s16.pt",          71.25),
    ("redteam_off100_s3_rush_s17", "rusher",   0.035, "checkpoints_portfolio_v1/pool_47/redteam_off100_s3_rush_s17.pt", 51.50),
    ("audit_s3_rush_s18",          "rusher",   0.030, "checkpoints_portfolio_v1/pool_47/audit_s3_rush_s18.pt",          48.00),
    ("redteam_off100_s3_rush_s19", "rusher",   0.025, "checkpoints_portfolio_v1/pool_47/redteam_off100_s3_rush_s19.pt", 36.50),
    ("audit_s3_rush_s15",          "rusher",   0.018, "checkpoints_portfolio_v1/pool_47/audit_s3_rush_s15.pt",          39.00),
    ("audit_s3_rush_c11",          "rusher",   0.012, "checkpoints_portfolio_v1/pool_47/audit_s3_rush_c11.pt",          22.00),
    # --- Group C: Cross / Tempo incl. `r17_s3_tempo_jugg` (6 opponents, exact sum = 0.145 = 14.5%) ---
    ("r17_s3_tempo_jugg",       "cross_tempo", 0.045, "checkpoints_portfolio_v1/pool_47/r17_s3_tempo_jugg.pt",       25.00),
    ("rt_off_s2_cross",         "cross_tempo", 0.030, "checkpoints_portfolio_v1/rt_off_s2_cross/best.pt",            31.50),
    ("audit_s2_cross_s17",      "cross_tempo", 0.025, "checkpoints_portfolio_v1/pool_47/audit_s2_cross_s17.pt",      33.00),
    ("audit_s2_cross_s19",      "cross_tempo", 0.020, "checkpoints_portfolio_v1/pool_47/audit_s2_cross_s19.pt",      23.50),
    ("farm_s18_counter",        "cross_tempo", 0.015, "checkpoints_portfolio_v1/pool_47/farm_s18_counter.pt",        32.00),
    ("audit_s2_cross_s18",      "cross_tempo", 0.010, "checkpoints_portfolio_v1/pool_47/audit_s2_cross_s18.pt",      19.50),
)

# Optional `--include-s20` additions (appended ONLY when each file exists on disk,
# then re-normalized per group to preserve the exact 54.0% / 31.5% / 14.5% split!)
OPTIONAL_S20_OFFSIDE_SPECS: Tuple[Tuple[str, str, float, str], ...] = (
    # (name, group, pre_norm_weight, rel_path)
    ("main_s20_search_v8_snap",     "macro",       0.050, "checkpoints_phase2_v8/main_s20_search_v8.pt"),
    ("audit_s1_main_s20",           "macro",       0.050, "checkpoints_phase2_v8/audit_s1_main/best.pt"),
    ("redteam_off100_s1_main_s20",  "macro",       0.050, "checkpoints_phase2_v8/redteam_off100_s1_main/best.pt"),
    ("redteam_off100_s3_rush_s20",  "rusher",      0.045, "checkpoints_phase2_v8/redteam_off100_s3_rush/best.pt"),
    ("audit_s3_rush_s20",           "rusher",      0.025, "checkpoints_phase2_v8/audit_s3_rush/best.pt"),
    ("audit_s2_cross_s20",          "cross_tempo", 0.025, "checkpoints_phase2_v8/audit_s2_cross/best.pt"),
)

# Top-10 Offside threats for Step 2 checkpoint selection (200g mirrored @ 42k each)
TOP10_OFFSIDE_SELECTION_THREATS: Tuple[str, ...] = (
    "audit_s1_main_s14",
    "main_s17_search_v5_snap",
    "rt_off_s1_main",
    "main_s18_search_v6_snap",
    "audit_s1_main_s15",
    "main_s15_search_v3_snap",
    "redteam_off100_s3_rush_s18",
    "off100_s3_rush",
    "rt_off_s3_rush",
    "r17_s3_tempo_jugg",
)

# High-threat opponents evaluated at 200g mirrored @ 42k in Step 3 full frozen matrix
HIGH_THREAT_200G_OFFSIDE: Tuple[str, ...] = (
    "audit_s1_main_s14",
    "audit_s1_main_s15",
    "audit_s1_main_s17",
    "audit_s1_main_s18",
    "audit_s1_main_s19",
    "main_s15_search_v3_snap",
    "main_s16_search_v4_snap",
    "main_s17_search_v5_snap",
    "main_s18_search_v6_snap",
    "main_s19_search_v7_snap",
    "rt_off_s1_main",
    "rt_off_s2_cross",
    "rt_off_s3_rush",
    "redteam_off100_s3_rush_s19",
    "redteam_off100_s3_rush_s18",
    "redteam_off100_s3_rush_s17",
    "off100_s3_rush",
    "audit_s3_rush_s16",
    "audit_s3_rush_s18",
    "audit_s2_cross_s17",
    "audit_s2_cross_s19",
    "r17_s3_tempo_jugg",
    "main_s20_search_v8_snap",
    "audit_s1_main_s20",
    "redteam_off100_s1_main_s20",
    "redteam_off100_s3_rush_s20",
)

SUPERHUMAN_REDTEAM_TARGET_PCT = 50.0
DUAL_LAYER_REDTEAM_CAP_PCT = 68.0
LP_MAX_RUSHER_WR_PCT = 38.0
LP_MIN_DFAREF_PCT = 99.5
LP_MIN_M4_MEAN_PCT = 96.0

_SEARCH_LINE_RE = re.compile(
    r"\[SEARCH U(?P<upd>\d+)\]\s+B=(?P<B>\d+)\s+"
    r"\(sp_roots=(?P<sp>\d+),\s*pfsp_roots=(?P<pfsp>\d+).*?"
    r"unique_maps=(?P<umaps>\d+)\)\s+"
    r"K=(?P<K>\d+)\s+R=(?P<R>\d+)\s+H=(?P<H>\d+)\s+\|\s+"
    r"Q_spread=(?P<q_mean>[-+0-9.eE]+)\s+\(max\s+(?P<q_max>[-+0-9.eE]+)\)\s+\|\s+"
    r"n_ptr_targets=(?P<n_ptr>\d+)\s+\|\s+"
    r"KL\s+(?P<kl_b>[-+0-9.eE]+)->(?P<kl_a>[-+0-9.eE]+)\s+\|\s+"
    r"PtrKL\s+(?P<pkl_b>[-+0-9.eE]+)->(?P<pkl_a>[-+0-9.eE]+)\s+\|\s+"
    r"VF\s+(?P<vf_b>[-+0-9.eE]+)->(?P<vf_a>[-+0-9.eE]+)\s+\((?P<el>[0-9.]+)s\)"
)


# =============================================================================
# Logging, Step Markers, and Math Helpers
# =============================================================================

def _log(msg: str, log_file: Optional[Path] = None) -> None:
    line = f"[{_utc_now()}][S21OffsideSpec] {msg}"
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


def _select_checkpoint_iterates(total_updates: int) -> Tuple[int, ...]:
    """Return `{u300, u400, u500}` for 500u, or the last <=3 100u saves for custom `--updates`."""
    if total_updates == 500:
        return (300, 400, 500)
    saves = [u for u in range(100, total_updates + 1, 100)]
    if total_updates not in saves and total_updates > 0:
        saves.append(total_updates)
    return tuple(saves[-3:]) if saves else (total_updates,)


def _redteam_iterates(redteam_updates: int) -> Tuple[int, ...]:
    saves = [u for u in range(100, redteam_updates + 1, 100)]
    if redteam_updates not in saves and redteam_updates > 0:
        saves.append(redteam_updates)
    return tuple(saves)


def compute_exact_nash_raw_weights(target_probs: Mapping[str, float]) -> Tuple[Dict[str, float], Dict[str, float]]:
    """
    Invert `rl.train_v5.compute_pfsp_probs_with_mix(raw_w, floor=0.005, uniform_mix=0.05)`
    so `--pfsp-mode nash --pfsp-init-weights-json` samples active defenders at the EXACT
    deployed Offside route probabilities `target_probs` with < 1e-6 error.
    """
    active = {k: float(v) for k, v in target_probs.items() if float(v) > 1e-9}
    k = len(active)
    if k <= 1:
        only = next(iter(active))
        return {only: 1.0}, {only: 1.0}
    tot = sum(active.values())
    norm = {nm: v / tot for nm, v in active.items()}
    names = sorted(norm.keys())
    p_tgt = np.array([norm[nm] for nm in names], dtype=np.float64)

    u_floor = 0.05 / float(k)
    if float(p_tgt.min()) <= u_floor + 0.005:
        raw = np.maximum(0.005, p_tgt - u_floor)
    else:
        raw = (p_tgt - u_floor) / 0.95
    raw = raw / float(raw.sum())
    eff = compute_pfsp_probs_with_mix(raw, floor=0.005, uniform_mix=0.05)
    raw_map = {nm: round(float(v), 8) for nm, v in zip(names, raw)}
    eff_map = {nm: round(float(v), 8) for nm, v in zip(names, eff)}
    return raw_map, eff_map


def combine_weighted_h2h(
    per_defender_res: Mapping[str, Mapping[str, Any]],
    weights: Mapping[str, float],
    *,
    flip_perspective: bool = False,
) -> Dict[str, Any]:
    """Combine per-defender mirrored H2H results under exact mixture `weights`."""
    from scripts.eval_v5_scoreboard import wilson_ci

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
            ng_est = int(r.get("games", r.get("total_eval_games", 200)))
            raw_w = int(round(ng_est * float(r["wr_pct"]) / 100.0))
            raw_d = 0
            raw_l = max(0, ng_est - raw_w)
        w_cnt = raw_l if flip_perspective else raw_w
        d_cnt = raw_d
        l_cnt = raw_w if flip_perspective else raw_l
        n_g = w_cnt + d_cnt + l_cnt
        wr_d = (100.0 - float(r["wr_pct"])) if flip_perspective else float(r["wr_pct"])
        ci_p = r.get("paired_ci95_pct") or r.get("wilson_ci95_pct") or [wr_d, wr_d]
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
    paired_lo = max(0.0, wr_mix - 1.96 * se_mix)
    paired_hi = min(100.0, wr_mix + 1.96 * se_mix)
    # Effective weighted Wilson CI using pooled sample size
    w_res = wilson_ci((wr_mix / 100.0) * max(tot_g, 1), max(tot_g, 1))
    w_lo, w_hi = float(w_res[-2]) * 100.0, float(w_res[-1]) * 100.0
    return {
        "wr_pct": round(wr_mix, 2),
        "wdl_pooled": f"{tot_w}-{tot_d}-{tot_l}",
        "n_games_pooled": tot_g,
        "paired_ci95_pct": [round(paired_lo, 2), round(paired_hi, 2)],
        "wilson_ci95_pct": [round(w_lo, 2), round(w_hi, 2)],
        "seat_skew_pp": round(skew_mix, 2),
        "avg_round": round(avg_r_mix, 2),
        "per_defender": per_d_compact,
    }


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
# Pool Curation (`pool_offside_30` + Optional `--include-s20` Re-Normalization)
# =============================================================================

def build_pool_offside_spec(
    *,
    include_s20: bool = False,
    s20_override_specs: Optional[Sequence[Tuple[str, str, float, str]]] = None,
    require_files_exist: bool = True,
) -> Dict[str, Any]:
    """
    Build the curated `pool_offside_30` specification (optionally appending existing
    `s20` Offside checkpoints when `include_s20=True`), enforcing:
      - Exact 30 base opponents with ZERO Long-4-only models & ZERO sub-15% relics
      - Exact group split: Group A Macro = 54.0%, Group B Rushers = 31.5%,
        Group C Cross/Tempo (incl. `r17_s3_tempo_jugg`) = 14.5%, total = 1.00000000
      - Single-opponent cap compliance (`max(w) <= PFSP_SINGLE_CAP = 0.16`)
    """
    if len(POOL_OFFSIDE_30_SPECS) != 30:
        raise RuntimeError(f"Expected exactly 30 base opponents in POOL_OFFSIDE_30_SPECS, got {len(POOL_OFFSIDE_30_SPECS)}")

    entries: Dict[str, Dict[str, Any]] = {}
    group_raw: Dict[str, Dict[str, float]] = {g: {} for g in GROUP_BUDGETS}
    missing_base: List[str] = []

    for nm, grp, w_raw, rel_p, ref_wr in POOL_OFFSIDE_30_SPECS:
        if grp not in GROUP_BUDGETS:
            raise ValueError(f"Invalid group {grp!r} for {nm}")
        if "long4" in nm.lower() or "endurance" in nm.lower():
            raise RuntimeError(f"Forbidden Long-4-only opponent in pool_offside_30: {nm}")
        if ref_wr < 15.0:
            raise RuntimeError(f"Forbidden sub-15% weak relic in pool_offside_30: {nm} ({ref_wr}%)")
        abs_p = (REPO_ROOT / rel_p).resolve()
        if require_files_exist and not abs_p.is_file():
            missing_base.append(f"{nm} -> {abs_p}")
        entries[nm] = {
            "name": nm,
            "group": grp,
            "rel_path": rel_p,
            "abs_path": str(abs_p),
            "ref_max_offside_wr_pct": ref_wr,
            "source_tag": "base_pool_offside_30",
        }
        group_raw[grp][nm] = float(w_raw)

    if missing_base:
        raise FileNotFoundError(
            f"Missing {len(missing_base)} required pool_offside_30 checkpoint(s):\n  "
            + "\n  ".join(missing_base)
        )

    # Verify exact base group budgets before any optional s20 additions
    for grp, target_sum in GROUP_BUDGETS.items():
        base_s = sum(group_raw[grp].values())
        if abs(base_s - target_sum) > 1e-9:
            raise RuntimeError(
                f"Base group {grp!r} sum={base_s:.8f} != target {target_sum:.8f}"
            )
    if "r17_s3_tempo_jugg" not in group_raw["cross_tempo"]:
        raise RuntimeError("`r17_s3_tempo_jugg` MUST be present in Group C (cross_tempo)!")

    s20_added: List[str] = []
    s20_missing_optional: List[str] = []
    if include_s20:
        cand_specs = OPTIONAL_S20_OFFSIDE_SPECS if s20_override_specs is None else s20_override_specs
        for nm, grp, w_raw, rel_p in cand_specs:
            if grp not in GROUP_BUDGETS:
                raise ValueError(f"Invalid s20 group {grp!r} for {nm}")
            if "long4" in nm.lower() or "endurance" in nm.lower():
                raise RuntimeError(f"Refusing to add Long-4-only model {nm} to Offside pool")
            abs_p = (REPO_ROOT / rel_p).resolve()
            if abs_p.is_file() or (not require_files_exist and s20_override_specs is not None):
                entries[nm] = {
                    "name": nm,
                    "group": grp,
                    "rel_path": rel_p,
                    "abs_path": str(abs_p),
                    "ref_max_offside_wr_pct": None,
                    "source_tag": "optional_s20",
                }
                group_raw[grp][nm] = float(w_raw)
                s20_added.append(nm)
            else:
                s20_missing_optional.append(f"{nm} ({rel_p})")

    # Re-normalize EACH group strictly to its exact target budget (`0.540 / 0.315 / 0.145`),
    # preserving the exact Macro / Rusher / Cross-Tempo split and exact total sum = 1.0!
    weights_unified: Dict[str, float] = {}
    group_totals: Dict[str, float] = {}
    group_counts: Dict[str, int] = {}

    for grp, target_budget in GROUP_BUDGETS.items():
        g_map = group_raw[grp]
        raw_tot = sum(g_map.values())
        scaled = {nm: round(target_budget * (v / raw_tot), 8) for nm, v in g_map.items()}
        drift = round(target_budget - sum(scaled.values()), 8)
        if abs(drift) > 0:
            top_nm = max(scaled.keys(), key=lambda k: (scaled[k], k))
            scaled[top_nm] = round(scaled[top_nm] + drift, 8)
        for nm, w_val in scaled.items():
            if w_val <= 0.0:
                raise RuntimeError(f"Non-positive weight for {nm}: {w_val}")
            if w_val > PFSP_SINGLE_CAP + 1e-9:
                raise RuntimeError(f"Weight for {nm} ({w_val:.6f}) exceeds single cap {PFSP_SINGLE_CAP}")
            weights_unified[nm] = w_val
            entries[nm]["weight"] = w_val
        group_totals[grp] = round(sum(scaled.values()), 8)
        group_counts[grp] = len(scaled)

    # Canonical sorted order for clean, deterministic JSON output
    pool_names = sorted(weights_unified.keys())
    weights_sorted = {nm: weights_unified[nm] for nm in pool_names}
    total_sum = sum(weights_sorted.values())
    final_drift = round(1.0 - total_sum, 8)
    if abs(final_drift) > 0:
        top_k = max(pool_names, key=lambda k: (weights_sorted[k], k))
        weights_sorted[top_k] = round(weights_sorted[top_k] + final_drift, 8)
        entries[top_k]["weight"] = weights_sorted[top_k]
    total_sum = sum(weights_sorted.values())
    if abs(total_sum - 1.0) > 1e-8:
        raise RuntimeError(f"Unified weights sum={total_sum:.10f} != 1.0")

    return {
        "pool_names": pool_names,
        "pool_count": len(pool_names),
        "weights": weights_sorted,
        "entries": {nm: entries[nm] for nm in pool_names},
        "group_counts": group_counts,
        "group_totals": group_totals,
        "group_pcts": {g: round(100.0 * v, 4) for g, v in group_totals.items()},
        "include_s20_requested": bool(include_s20),
        "s20_added": s20_added,
        "s20_missing_optional": s20_missing_optional,
        "min_weight": min(weights_sorted.values()),
        "max_weight": max(weights_sorted.values()),
        "weight_sum": round(total_sum, 8),
    }


def write_and_validate_pfsp_init_json(
    pool_spec: Mapping[str, Any],
    out_path: Path,
) -> Dict[str, Any]:
    """
    Write ONE clean unified `weights` dict into `pfsp_init_weights_s21_offside.json`
    (NO `off_weights`/`long4_weights`/`mm_weights`, `regime_scoped: False`) and
    validate strictly via `rl.train_v5.load_and_validate_pfsp_init_weights(..., pfsp_mode="nash_adapt")`.
    """
    pool_names: List[str] = list(pool_spec["pool_names"])
    weights: Dict[str, float] = dict(pool_spec["weights"])

    payload: Dict[str, Any] = {
        "schema": "v5_pfsp_init_weights_v1_offside_specialist",
        "created_utc": _utc_now(),
        "description": (
            "Unified 8-slot Offside specialist PFSP prior weights for s21_offside_specialist "
            "(Group A Macro 54.0% / Group B Rushers 31.5% / Group C Cross-Tempo incl. "
            "r17_s3_tempo_jugg 14.5%; ZERO Long-4-only models, ZERO sub-15% weak relics)."
        ),
        "regime_scoped": False,
        "pool_count": len(pool_names),
        "pool_names": pool_names,
        "meta": {
            "group_budgets": dict(GROUP_BUDGETS),
            "group_counts": dict(pool_spec["group_counts"]),
            "group_pcts": dict(pool_spec["group_pcts"]),
            "include_s20_requested": bool(pool_spec["include_s20_requested"]),
            "s20_added": list(pool_spec["s20_added"]),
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

    _write_json_atomic(out_path, payload)
    # Re-read from disk to confirm JSON round-trip passes validator identically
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
# Step 1 Training CLI & Step 4 Red-Team CLI Builders
# =============================================================================

def build_train_s21_offside_cmd(
    *,
    init_ckpt: Path,
    pool_dir: Path,
    pfsp_init_path: Path,
    save_dir: Path,
    log_file: Path,
    updates: int = DEFAULT_UPDATES,
    seed: int = DEFAULT_SEED,
    data_dir: str = "data",
) -> List[str]:
    """
    Exact Step 1 Training CLI for `s21_offside_specialist`:
      - 100% Offside (`data/maps/offside.toml`), `mode=35`, `N=256`, `T=256`, `max_ticks=42000`, `save_every=100`
      - Pure RL invariants: `--sim2real --shaping 0.0 --kl-anchor-coef 0.0 --wait1-only --disable-reserve --no-dual-selfplay`
        (NO `--forbid-subbrf-farm-p2`, NO surgical resets, NO fork archives!)
      - Unified 8-slot `nash_adapt` PFSP (NO `--pfsp-regime-scoped`, `--pfsp-offside-slots 0`, `--pfsp-long4-slots 0`)
      - Search `12 SP + 12 PFSP = 24` Offside roots every 12u with CRITICAL `--search-max-per-map 12`!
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
        # Pure RL invariants (NO --forbid-subbrf-farm-p2, NO surgical resets, NO fork archives!)
        "--sim2real",
        "--shaping", "0.0",
        "--kl-anchor-coef", "0.0",
        "--wait1-only",
        "--disable-reserve",
        "--no-dual-selfplay",
        "--v4-league-frac", "0",
        "--allow-hash-mismatch",
        # Core PPO / Rollout schedule
        "--mode", "35",
        "--num-envs", "256",
        "--rollout-steps", "256",
        "--ppo-epochs", "2",
        "--minibatches", "8",
        "--updates", str(int(updates)),
        "--save-every", "100",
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
        # Offside Search: 12 SP + 12 PFSP = 24 Offside roots with CRITICAL --search-max-per-map 12!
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
        "--run-name", "s21_offside_specialist",
        "--log-file", str(log_file),
    ]


def build_redteam_s21_cmd(
    *,
    name: str,
    max_ticks: int,
    init_ckpt: Path,
    target_dir: Path,
    save_dir: Path,
    log_file: Path,
    seed: int,
    dpq_ltc: bool,
    updates: int = DEFAULT_REDTEAM_UPDATES,
    pfsp_mode: str = "uniform",
    pfsp_k_sim: int = 1,
    pfsp_init_weights_json: Optional[Path] = None,
    data_dir: str = "data",
) -> List[str]:
    """True superhuman `mode=0` (`512/512`, ZERO bots!) Offside Red-Team exploiter CLI."""
    cmd = [
        PY_EXE, "-m", "rl.train_v5",
        "--data-dir", data_dir,
        "--map-paths", OFFSIDE_MAP_REL,
        "--save-dir", str(save_dir),
        "--run-name", f"s21_offside_{name}",
        "--init-ckpt", str(init_ckpt),
        "--mode", "0",
        "--league-dir", str(target_dir),
        "--league-frac", "1.0",
        "--pfsp-mode", str(pfsp_mode),
        "--pfsp-k-sim", str(int(pfsp_k_sim)),
        "--num-envs", "512",
        "--rollout-steps", "256",
        "--ppo-epochs", "2",
        "--minibatches", "8",
        "--lr", "2.0e-4",
        "--lr-end", "4.0e-5",
        "--critic-lr", "5.0e-4",
        "--ent-coef", "0.004",
        "--ent-coef-end", "0.0005",
        "--sub-ent-mult", "0.10",
        "--actor-adam-eps", "1e-7",
        "--clip-coef", "0.15",
        "--target-kl", "0.02",
        "--gamma", "1.0",
        "--gae-lambda", "0.996",
        "--kl-anchor-coef", "0.0",
        "--shaping", "0.0",
        "--max-ticks", str(int(max_ticks)),
        "--map-summary-dim", "48",
        "--tower-encoder-mode", "decoupled_v1",
        "--sim2real",
        "--wait1-only",
        "--disable-reserve",
        "--no-dual-selfplay",
        "--v4-league-frac", "0",
        "--allow-hash-mismatch",
        "--critic-warmup-updates", "0",
        "--no-zero-critic-farm-p2-init",
        "--search-every", "0",
        "--updates", str(int(updates)),
        "--save-every", "100",
        "--exploiter-early-stop-wr", "0.0",
        "--seed", str(int(seed)),
        "--log-file", str(log_file),
    ]
    if dpq_ltc:
        cmd.extend(["--decoupled-ptr-query", "--legal-target-cond"])
    if pfsp_init_weights_json is not None:
        cmd.extend([
            "--pfsp-init-weights-json", str(pfsp_init_weights_json),
            "--pfsp-switch-every", "1",
        ])
    return cmd


def validate_train_cmd_invariants(train_cmd: Sequence[str], *, updates: int, seed: int) -> Dict[str, Any]:
    """
    Strictly verify every Track B invariant on the Step 1 `rl.train_v5` CLI AND parse
    it through `rl.train_v5.parse_args(...)` so typos or unsupported flags fail fast!
    """
    if len(train_cmd) < 4 or train_cmd[1:3] != ["-m", "rl.train_v5"]:
        raise RuntimeError(f"Unexpected train_cmd header: {train_cmd[:4]}")

    ns = train_v5_parse_args(list(train_cmd[3:]))

    # 100% Offside map & core rollout invariants
    assert ns.map_paths == [OFFSIDE_MAP_REL], f"Expected 100% Offside map, got {ns.map_paths}"
    assert int(ns.mode) == 35, f"Expected mode=35, got {ns.mode}"
    assert int(ns.num_envs) == 256, f"Expected num_envs=256, got {ns.num_envs}"
    assert int(ns.rollout_steps) == 256, f"Expected rollout_steps=256, got {ns.rollout_steps}"
    assert int(ns.max_ticks) == 42000, f"Expected max_ticks=42000, got {ns.max_ticks}"
    assert int(ns.updates) == int(updates), f"Expected updates={updates}, got {ns.updates}"
    assert int(ns.save_every) == 100, f"Expected save_every=100, got {ns.save_every}"
    assert int(ns.seed) == int(seed), f"Expected seed={seed}, got {ns.seed}"

    # Pure RL invariants (NO forbid-subbrf-farm-p2, NO surgical resets, NO forks!)
    assert bool(ns.sim2real) is True
    assert abs(float(ns.shaping) - 0.0) < 1e-12
    assert abs(float(ns.kl_anchor_coef) - 0.0) < 1e-12
    assert bool(ns.wait1_only) is True
    assert bool(ns.disable_reserve) is True
    assert bool(ns.no_dual_selfplay) is True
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
    assert int(ns.pfsp_nash_min_explore) == 20
    assert abs(float(ns.pfsp_nash_min_floor) - 0.010) < 1e-9
    assert abs(float(ns.pfsp_nash_single_cap) - 0.16) < 1e-9
    assert bool(ns.pfsp_continuous_severity) is True
    assert bool(ns.pfsp_offside_track) is True

    # CRITICAL Search checks: 12 SP + 12 PFSP = 24 Offside roots with --search-max-per-map 12!
    assert int(ns.search_every) == 12
    assert int(ns.search_roots) == 12
    assert int(ns.search_pfsp_roots) == 12
    assert int(ns.search_pfsp_offside_roots) == 0
    assert int(ns.search_pfsp_long4_roots) == 0
    assert int(ns.search_max_per_map) == 12
    assert int(ns.search_k) == 8
    assert int(ns.search_r) == 8
    assert int(ns.search_h) == 144
    assert abs(float(ns.search_c_scale) - 0.6) < 1e-9
    assert abs(float(ns.search_ptr_c_scale) - 1.0) < 1e-9
    assert abs(float(ns.search_ptr_kl_weight) - 1.2) < 1e-9
    assert abs(float(ns.search_distill_actor_lr) - 1.1e-4) < 1e-12
    assert abs(float(ns.search_distill_critic_lr) - 1.6e-4) < 1e-12
    assert int(ns.search_distill_steps) == 3
    assert bool(ns.search_probe_ptr) is True
    assert bool(ns.force_macro_probe) is True

    # Optimizer / Entropy / Discount checks
    assert abs(float(ns.lr) - 3.5e-5) < 1e-12
    assert abs(float(ns.lr_end) - 1.0e-5) < 1e-12
    assert abs(float(ns.critic_lr) - 1.6e-4) < 1e-12
    assert int(ns.critic_warmup_updates) == 8
    assert abs(float(ns.ent_coef) - 0.0010) < 1e-12
    assert abs(float(ns.ent_coef_end) - 0.00025) < 1e-12
    assert abs(float(ns.sub_ent_mult) - 0.06) < 1e-9
    assert abs(float(ns.gamma) - 1.0) < 1e-9
    assert abs(float(ns.gae_lambda) - 0.996) < 1e-9

    return {
        "parsed_ok": True,
        "map_paths": list(ns.map_paths),
        "mode": int(ns.mode),
        "updates": int(ns.updates),
        "max_ticks": int(ns.max_ticks),
        "pfsp_mode": str(ns.pfsp_mode),
        "pfsp_k_sim": int(ns.pfsp_k_sim),
        "pfsp_offside_slots": int(ns.pfsp_offside_slots),
        "pfsp_long4_slots": int(ns.pfsp_long4_slots),
        "pfsp_regime_scoped": bool(ns.pfsp_regime_scoped),
        "search_roots": int(ns.search_roots),
        "search_pfsp_roots": int(ns.search_pfsp_roots),
        "search_max_per_map": int(ns.search_max_per_map),
        "total_search_roots_per_round": int(ns.search_roots) + int(ns.search_pfsp_roots),
    }


def parse_s21_search_telemetry(
    train_log: Path,
    *,
    metrics_jsonl: Optional[Path] = None,
) -> Dict[str, Any]:
    if not train_log.is_file():
        return {"rounds": [], "count": 0, "nan_lines": -1}
    text = train_log.read_text(encoding="utf-8", errors="replace")
    nan_lines = count_nan_lines(train_log)
    rounds: List[Dict[str, Any]] = []
    for line in text.splitlines():
        m = _SEARCH_LINE_RE.search(line)
        if m:
            rounds.append({
                "upd": int(m.group("upd")),
                "B": int(m.group("B")),
                "sp_roots": int(m.group("sp")),
                "pfsp_roots": int(m.group("pfsp")),
                "unique_maps": int(m.group("umaps")),
                "K": int(m.group("K")),
                "R": int(m.group("R")),
                "H": int(m.group("H")),
                "q_spread_mean": float(m.group("q_mean")),
                "q_spread_max": float(m.group("q_max")),
                "n_ptr_targets": int(m.group("n_ptr")),
                "kl_before": float(m.group("kl_b")),
                "kl_after": float(m.group("kl_a")),
                "ptr_kl_before": float(m.group("pkl_b")),
                "ptr_kl_after": float(m.group("pkl_a")),
                "vf_before": float(m.group("vf_b")),
                "vf_after": float(m.group("vf_a")),
                "elapsed_s": float(m.group("el")),
            })
    n = len(rounds)
    out: Dict[str, Any] = {"count": n, "nan_lines": nan_lines, "rounds": rounds}
    if n > 0:
        mean_q = sum(r["q_spread_mean"] for r in rounds) / n
        max_q = max(r["q_spread_max"] for r in rounds)
        mean_kl_b = sum(r["kl_before"] for r in rounds) / n
        mean_kl_a = sum(r["kl_after"] for r in rounds) / n
        mean_pkl_b = sum(r["ptr_kl_before"] for r in rounds) / n
        mean_pkl_a = sum(r["ptr_kl_after"] for r in rounds) / n
        out.update({
            "first_upd": rounds[0]["upd"],
            "last_upd": rounds[-1]["upd"],
            "mean_sp_roots": round(sum(r["sp_roots"] for r in rounds) / n, 2),
            "mean_pfsp_roots": round(sum(r["pfsp_roots"] for r in rounds) / n, 2),
            "mean_total_roots": round(sum(r["B"] for r in rounds) / n, 2),
            "q_spread_mean_avg": round(mean_q, 5),
            "q_spread_max_overall": round(max_q, 5),
            "n_ptr_targets_total": sum(r["n_ptr_targets"] for r in rounds),
            "kl_before_avg": round(mean_kl_b, 5),
            "kl_after_avg": round(mean_kl_a, 5),
            "kl_reduction_pct": round(100.0 * (mean_kl_b - mean_kl_a) / max(mean_kl_b, 1e-9), 2),
            "ptr_kl_before_avg": round(mean_pkl_b, 5),
            "ptr_kl_after_avg": round(mean_pkl_a, 5),
            "ptr_kl_reduction_pct": round(100.0 * (mean_pkl_b - mean_pkl_a) / max(mean_pkl_b, 1e-9), 2),
        })
    if metrics_jsonl is not None and metrics_jsonl.is_file():
        recs = []
        for ln in metrics_jsonl.read_text(encoding="utf-8", errors="replace").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            try:
                recs.append(json.loads(ln))
            except json.JSONDecodeError:
                pass
        if recs:
            tail = recs[-min(100, len(recs)):]
            out["tail_metrics"] = {
                "n_logged_updates": len(recs),
                "tail_wr_pct_mean": round(sum(float(r.get("wr_pct", 0.0) or 0.0) for r in tail) / len(tail), 2),
                "tail_avg_round_mean": round(sum(float(r.get("avg_round", 0.0) or 0.0) for r in tail) / len(tail), 2),
                "tail_wasted_01_11_mean": round(sum(float(r.get("upg_f_wasted_01_11", 0.0) or 0.0) for r in tail) / len(tail), 3),
                "tail_brf_42_mean": round(sum(float(r.get("upg_f_brf_42", 0.0) or 0.0) for r in tail) / len(tail), 3),
            }
    return out


# =============================================================================
# Step 3 Helpers: Frozen 50+ Offside Matrix & Multi-Constraint Minimax LP
# =============================================================================

def _assemble_frozen_offside_catalog(pool_spec: Mapping[str, Any]) -> Dict[str, Path]:
    """
    Assemble the full `46+`-opponent frozen Offside evaluation catalog:
      - ALL 47 opponents from `checkpoints_portfolio_v1/pool_47/`
      - ALL 3 Portfolio v1 Offside `mode=0` red-team models (`rt_off_s1_main`,
        `rt_off_s2_cross`, `rt_off_s3_rush`)
      - Any optional `s20` checkpoints present in `pool_spec` (when `--include-s20`)
    Total: 50 to 56 frozen Offside opponents (strictly >= 46).
    """
    catalog: Dict[str, Path] = {}
    pool47_dir = (REPO_ROOT / POOL_47_SRC_REL).resolve()
    for p in sorted(pool47_dir.glob("*.pt")):
        catalog[p.stem] = p.resolve()
    for nm, info in pool_spec["entries"].items():
        p = Path(info["abs_path"]).resolve()
        if p.is_file():
            catalog[nm] = p
    if len(catalog) < 46:
        raise RuntimeError(f"Expected >= 46 frozen Offside opponents, found {len(catalog)}")
    return dict(sorted(catalog.items()))


def _load_reference_offside_metadata() -> Tuple[Dict[str, Dict[str, float]], Dict[str, Dict[str, float]]]:
    """
    Load existing `{s16, s18, s19}` Offside payoff matrix (47 pool + 3 `rt_off_*`
    per-defender results from Portfolio v1) and their core Offside benchmarks
    (`dfa_ref_wr`, `r13_punisher_wr`, `m4_mean_wr`, `m4_worst_wr`).
    """
    pv1_path = (REPO_ROOT / PORTFOLIO_V1_SUMMARY_REL).resolve()
    ref_matrix: Dict[str, Dict[str, float]] = {}
    if pv1_path.is_file():
        pv1 = json.loads(pv1_path.read_text(encoding="utf-8"))
        m3 = ((pv1.get("step1a_offside_minimax") or {}).get("matrix_3x47") or {})
        for att, row in m3.items():
            ref_matrix[str(att)] = {str(d): round(float(v), 2) for d, v in row.items() if d in ("s16", "s18", "s19")}
        # Also pull exact Portfolio v1 `rt_off_*` per-defender results (200g mirrored each!)
        rt_map = ((pv1.get("step2_mode0_route_redteam") or {}).get("exploiters") or {})
        for rt_nm in ("rt_off_s1_main", "rt_off_s2_cross", "rt_off_s3_rush"):
            per_d = (rt_map.get(rt_nm) or {}).get("best_per_defender") or {}
            if all(d in per_d for d in ("s16", "s18", "s19")):
                ref_matrix[rt_nm] = {
                    d: round(float(per_d[d]["wr_pct"]), 2) for d in ("s16", "s18", "s19")
                }

    ref_bench: Dict[str, Dict[str, float]] = {}
    for d_nm, rel_s in REFERENCE_SUMMARY_JSONS.items():
        sp = (REPO_ROOT / rel_s).resolve()
        if not sp.is_file():
            continue
        sd = json.loads(sp.read_text(encoding="utf-8"))
        oe = next(iter((sd.get("offside_eval") or {}).values()), {})
        ref_bench[d_nm] = {
            "dfa_ref_wr": float(oe.get("dfa_ref_wr", 0.0)),
            "r13_punisher_wr": float(oe.get("r13_punisher_wr", 0.0)),
            "m4_mean_wr": float(oe.get("m4_mean_wr", 0.0)),
            "m4_worst_wr": float(oe.get("m4_worst_wr", 0.0)),
        }
    return ref_matrix, ref_bench


def solve_s21_offside_route_candidates(
    *,
    matrix_by_attacker: Mapping[str, Mapping[str, float]],
    defender_metrics: Mapping[str, Mapping[str, float]],
    attacker_names: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    Invoke `solve_route_minimax_lp` from `scripts/build_portfolio_v2.py` to compare:
      1. Solo `s21 (1.0)`
      2. 2-model minimax `{s21, s16}`
      3. 4-model minimax `{s21, s16, s18, s19}`
    under BOTH:
      - Track B's strict Grandmaster constraints:
        `A_pre20 <= 0`, `R7 <= 0`, `DfaRef >= 99.5%`, `M4 >= 96%`, `worst_rusher <= 38%`
      - Unconstrained reference minimax LP (for full transparency & safe fallback if
        any single constraint is mathematically tight on the realized matrix).
    """
    att_list = sorted(matrix_by_attacker.keys()) if attacker_names is None else [str(a) for a in attacker_names]
    roles = classify_attackers_by_role(att_list)
    rusher_cols = roles["rusher_cols"]
    macro_cols = roles["macro_cols"]

    def _run_one(defs: Sequence[str], *, strict: bool) -> Dict[str, Any]:
        M, def_list, a_list = matrix_dict_to_array(matrix_by_attacker, defs, att_list)
        dfa_vec = {d: float(defender_metrics[d]["dfa_ref_wr"]) for d in def_list}
        m4_mean_vec = {d: float(defender_metrics[d]["m4_mean_wr"]) for d in def_list}
        m4_worst_vec = {d: float(defender_metrics[d]["m4_worst_wr"]) for d in def_list}
        r13p_vec = {d: float(defender_metrics[d]["r13_punisher_wr"]) for d in def_list}
        a_pre20_vec = {d: float(defender_metrics[d]["a_pre20_dv"]) for d in def_list}
        r7_vec = {d: float(defender_metrics[d]["r7_dv"]) for d in def_list}

        kwargs: Dict[str, Any] = {
            "defender_names": def_list,
            "attacker_names": a_list,
            "wr_unit": "pct",
            "rusher_cols": rusher_cols,
            "macro_cols": macro_cols,
            "dfa_ref_wr": dfa_vec,
            "r13p_wr": r13p_vec,
            "m4_worst_wr": m4_worst_vec,
            "lexicographic_tiebreak": True,
            "rusher_tiebreak_weight": 0.25,
        }
        if strict:
            kwargs.update({
                "max_rusher_wr": LP_MAX_RUSHER_WR_PCT,
                "min_dfa_ref": LP_MIN_DFAREF_PCT,
                "extra_linear_constraints": [
                    (a_pre20_vec, "<=", 0.0),
                    (r7_vec, "<=", 0.0),
                    (m4_mean_vec, ">=", LP_MIN_M4_MEAN_PCT),
                ],
            })
        res = solve_route_minimax_lp(M, **kwargs)
        if res.get("feasible"):
            w = res["weights"]
            res["expected_a_pre20_dv"] = round(sum(float(w[d]) * a_pre20_vec[d] for d in def_list), 6)
            res["expected_r7_dv"] = round(sum(float(w[d]) * r7_vec[d] for d in def_list), 6)
            res["expected_dfa_ref_wr"] = round(sum(float(w[d]) * dfa_vec[d] for d in def_list), 2)
            res["expected_m4_mean_wr"] = round(sum(float(w[d]) * m4_mean_vec[d] for d in def_list), 2)
            res["expected_m4_worst_wr"] = round(sum(float(w[d]) * m4_worst_vec[d] for d in def_list), 2)
            res["strict_constraints_satisfied"] = bool(
                res["expected_a_pre20_dv"] <= 1e-9
                and res["expected_r7_dv"] <= 1e-9
                and res["expected_dfa_ref_wr"] >= LP_MIN_DFAREF_PCT - 1e-6
                and res["expected_m4_mean_wr"] >= LP_MIN_M4_MEAN_PCT - 1e-6
                and float(res["worst_rusher_wr_pct"] or 100.0) <= LP_MAX_RUSHER_WR_PCT + 1e-6
            )
        else:
            res["strict_constraints_satisfied"] = False
        return res

    candidates = {
        "solo_s21_strict": _run_one(["s21"], strict=True),
        "pair_s21_s16_strict": _run_one(["s21", "s16"], strict=True),
        "quad_s21_s16_s18_s19_strict": _run_one(["s21", "s16", "s18", "s19"], strict=True),
        "solo_s21_unconstrained": _run_one(["s21"], strict=False),
        "pair_s21_s16_unconstrained": _run_one(["s21", "s16"], strict=False),
        "quad_s21_s16_s18_s19_unconstrained": _run_one(["s21", "s16", "s18", "s19"], strict=False),
    }

    # Winner selection policy:
    # 1. Prefer strict-feasible candidates (`A_pre20<=0`, `R7<=0`, `DfaRef>=99.5%`, `M4>=96%`, `worst_rusher<=38%`).
    # 2. If solo `s21` is strict-feasible AND within 1.0 pp of the best strict-feasible mixture, pick solo `s21`!
    # 3. Else pick the lowest minimax_attacker_wr_pct strict-feasible candidate (tie-break: smaller support, lower worst_rusher).
    # 4. If none satisfy all strict constraints simultaneously, fall back to lowest-minimax unconstrained candidate
    #    (preferring `{s21, s16}` / `{s21, s16, s18, s19}` / `solo_s21`) and mark `strict_feasible_any=False`.
    strict_keys = ("solo_s21_strict", "pair_s21_s16_strict", "quad_s21_s16_s18_s19_strict")
    strict_feas = [k for k in strict_keys if candidates[k].get("feasible")]
    if strict_feas:
        best_strict_wr = min(float(candidates[k]["minimax_attacker_wr_pct"]) for k in strict_feas)
        if "solo_s21_strict" in strict_feas and float(candidates["solo_s21_strict"]["minimax_attacker_wr_pct"]) <= best_strict_wr + 1.0:
            selected_key = "solo_s21_strict"
        else:
            selected_key = min(
                strict_feas,
                key=lambda k: (
                    float(candidates[k]["minimax_attacker_wr_pct"]),
                    len(candidates[k]["active_defenders"]),
                    float(candidates[k]["worst_rusher_wr_pct"] or 100.0),
                ),
            )
    else:
        uncon_keys = ("solo_s21_unconstrained", "pair_s21_s16_unconstrained", "quad_s21_s16_s18_s19_unconstrained")
        best_uncon_wr = min(float(candidates[k]["minimax_attacker_wr_pct"]) for k in uncon_keys)
        if float(candidates["solo_s21_unconstrained"]["minimax_attacker_wr_pct"]) <= best_uncon_wr + 1.0:
            selected_key = "solo_s21_unconstrained"
        else:
            selected_key = min(
                uncon_keys,
                key=lambda k: (
                    float(candidates[k]["minimax_attacker_wr_pct"]),
                    len(candidates[k]["active_defenders"]),
                    float(candidates[k]["worst_rusher_wr_pct"] or 100.0),
                ),
            )

    chosen = candidates[selected_key]
    return {
        "attacker_count": len(att_list),
        "rusher_count": len(rusher_cols),
        "macro_count": len(macro_cols),
        "constraints": {
            "max_a_pre20_dv": 0.0,
            "max_r7_dv": 0.0,
            "min_dfa_ref_pct": LP_MIN_DFAREF_PCT,
            "min_m4_mean_pct": LP_MIN_M4_MEAN_PCT,
            "max_rusher_wr_pct": LP_MAX_RUSHER_WR_PCT,
        },
        "candidates": candidates,
        "strict_feasible_keys": strict_feas,
        "selected_key": selected_key,
        "selected_weights": dict(chosen["active_defenders"]),
        "selected_minimax_wr_pct": chosen["minimax_attacker_wr_pct"],
        "selected_worst_attacker": chosen["worst_attacker"],
        "selected_worst_rusher_wr_pct": chosen["worst_rusher_wr_pct"],
        "selected_worst_rusher": chosen["worst_rusher"],
        "selected_strict_satisfied": bool(chosen.get("strict_constraints_satisfied", False)),
    }


# =============================================================================
# Step 5 Helper: Markdown Report Generator (`docs/s21_offside_specialist_report.md`)
# =============================================================================

def render_s21_report_md(summary: Mapping[str, Any]) -> str:
    cfg = summary["config"]
    st0 = summary["step0_setup"]
    tr = summary["step1_training"]
    s2 = summary["step2_ckpt_selection"]
    s3 = summary["step3_matrix_and_lp"]
    s4 = summary["step4_mode0_redteam"]
    s5 = summary["step5_critic_and_hygiene"]

    lp = s3["lp_comparison"]
    sel_w = lp["selected_weights"]
    sel_w_str = ", ".join(f"`{k}: {v:.4f}`" for k, v in sel_w.items())
    rt_pass = bool(s4["superhuman_all_le_50_passed"])
    verdict_str = "SUPERHUMAN PASS (ALL 3 RED-TEAMS <= 50.0%)" if rt_pass else (
        "DUAL-LAYER PASS (<= 68.0%, ABOVE 50.0% SUPERHUMAN TARGET)"
        if s4["dual_layer_all_le_68_passed"]
        else "NEEDS FOLLOW-UP (> 68.0% RED-TEAM BREACH)"
    )

    lines: List[str] = [
        "# Wave-2 `s21_offside_specialist` — Offside Specialist Certification Report",
        "",
        f"- **Timestamp (UTC):** `{summary['timestamp_utc']}`",
        f"- **Init Checkpoint:** `{cfg['init_ckpt']}`",
        f"- **Promoted Checkpoint:** `{cfg['release_ckpt']}` (selected iterate: **`{s2['selected_iterate']}`**)",
        f"- **Winning Offside Route:** `{lp['selected_key']}` -> {sel_w_str}",
        f"- **Summary JSON:** `{cfg['summary_json']}`",
        f"- **Verdict:** **{verdict_str}**",
        "",
        "---",
        "",
        "## 1. Training Configuration & `pool_offside_30` Composition",
        "",
        f"- **Map:** 100% Offside (`{OFFSIDE_MAP_REL}`), `mode=35`, `N=256`, `T=256`, `max_ticks=42000`, `updates={cfg['updates']}`, `save_every=100`, `seed={cfg['seed']}`.",
        "- **Pure RL Invariants:** `--sim2real --shaping 0.0 --kl-anchor-coef 0.0 --wait1-only --disable-reserve --no-dual-selfplay` (NO `--forbid-subbrf-farm-p2`, NO surgical resets, NO fork archives).",
        f"- **Unified 8-Slot Offside PFSP:** `nash_adapt`, `K_sim=8`, `offside_slots=0`, `long4_slots=0`, `regime_scoped=False`, `min_explore=20`, `min_floor=0.010`, `single_cap=0.16`, `continuous_severity=True`, `offside_track=True`.",
        "- **Search:** `every=12`, `12 SP + 12 PFSP = 24` Offside roots (`--search-max-per-map 12`), `K=8`, `R=8`, `H=144`, `c_scale=0.6`, `ptr_c_scale=1.0`, `ptr_kl_weight=1.2`, `distill_lr=1.1e-4/1.6e-4`, `steps=3`.",
        f"- **Pool Size:** `{st0['pool_count']}` curated Offside opponents (`--include-s20={cfg['include_s20']}`, added s20: `{st0['s20_added']}`): "
        f"Group A Macro = **{st0['group_pcts']['macro']:.2f}%** (`{st0['group_counts']['macro']}`), "
        f"Group B Rushers = **{st0['group_pcts']['rusher']:.2f}%** (`{st0['group_counts']['rusher']}`), "
        f"Group C Cross/Tempo incl. `r17_s3_tempo_jugg` = **{st0['group_pcts']['cross_tempo']:.2f}%** (`{st0['group_counts']['cross_tempo']}`).",
        "",
    ]

    st_telem = tr.get("search_telemetry") or {}
    lines.extend([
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
        "## 2. Step 2 — Checkpoint Selection (`{u300, u400, u500}`)",
        "",
        "| Iterate | DfaRef | R13P | M2 Macro | M4 Mean | M4 Worst (`r17_s3_tempo_jugg`) | M5 | Top-10 Worst WR | Top-10 Worst Rusher | Top-10 Mean WR | Selected |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ])

    for it_lbl, rec in s2["candidates"].items():
        off = rec["offside_full"]
        sel_flag = "**YES**" if it_lbl == s2["selected_iterate"] else ""
        lines.append(
            f"| `{it_lbl}` | {off['dfa_ref_wr']:.2f}% | {off['r13_punisher_wr']:.2f}% | "
            f"{off['m2_10bot_macro_wr']:.2f}% | {off['m4_mean_wr']:.2f}% | "
            f"{off['m4_worst_wr']:.2f}% (`{off.get('r17_s3_tempo_jugg_wr', 0.0):.2f}%`) | "
            f"{off['m5_passed_count']}/3 | {rec['top10_worst_wr_pct']:.2f}% ({rec['top10_worst_opp']}) | "
            f"{rec['top10_worst_rusher_wr_pct']:.2f}% | {rec['top10_mean_wr_pct']:.2f}% | {sel_flag} |"
        )

    lines.extend([
        "",
        "---",
        "",
        f"## 3. Step 3 — Full {lp['attacker_count']}-Opponent Frozen Offside Matrix & Minimax LP",
        "",
        f"Constraints: `A_pre20 <= 0`, `R7 <= 0`, `DfaRef >= {LP_MIN_DFAREF_PCT}%`, `M4 >= {LP_MIN_M4_MEAN_PCT}%`, `worst_rusher <= {LP_MAX_RUSHER_WR_PCT}%`.",
        "",
        "| Candidate | Feasible | Active Weights | Minimax Worst WR | Worst Attacker | Worst Rusher WR | Exp DfaRef | Exp M4 Mean | Exp `A_pre20` | Exp `R7` |",
        "|---|:---:|---|---:|---|---:|---:|---:|---:|---:|",
    ])
    for ck in (
        "solo_s21_strict",
        "pair_s21_s16_strict",
        "quad_s21_s16_s18_s19_strict",
        "solo_s21_unconstrained",
        "pair_s21_s16_unconstrained",
        "quad_s21_s16_s18_s19_unconstrained",
    ):
        cv = lp["candidates"][ck]
        if not cv.get("feasible"):
            lines.append(f"| `{ck}` | No | — | — | — | — | — | — | — | — |")
        else:
            w_s = ", ".join(f"{d}:{w:.3f}" for d, w in cv["active_defenders"].items())
            mark = " **(SELECTED)**" if ck == lp["selected_key"] else ""
            lines.append(
                f"| `{ck}`{mark} | Yes | `{w_s}` | {cv['minimax_attacker_wr_pct']:.2f}% | "
                f"`{cv['worst_attacker']}` | {cv['worst_rusher_wr_pct']:.2f}% | "
                f"{cv['expected_dfa_ref_wr']:.2f}% | {cv['expected_m4_mean_wr']:.2f}% | "
                f"{cv['expected_a_pre20_dv']:+.6f} | {cv['expected_r7_dv']:+.6f} |"
            )

    lines.extend([
        "",
        "---",
        "",
        f"## 4. Step 4 — True Superhuman `{cfg['redteam_updates']}u` `mode=0` (`512/512`, ZERO Bots!) Red-Team",
        "",
        f"Target Offside Route: `{lp['selected_key']}` ({sel_w_str}) | Superhuman Target: **`<= {SUPERHUMAN_REDTEAM_TARGET_PCT:.1f}%`**.",
        "",
        "| Red-Team Exploiter | Max Ticks | Init Ckpt | Curve (`u100..u500`) | Best (Iter) | Paired 95% CI | Seat Skew | `<= 50.0%` |",
        "|---|---:|---|---|---:|---|---:|:---:|",
    ])
    for rt_nm, rt_rec in s4["exploiters"].items():
        curve_s = " / ".join(f"{k}:{v['wr_pct']:.1f}%" for k, v in rt_rec["iterates"].items())
        ok50 = "**PASS**" if float(rt_rec["best_wr_pct"]) <= SUPERHUMAN_REDTEAM_TARGET_PCT else "MISS"
        lines.append(
            f"| `{rt_nm}` | {rt_rec['max_ticks']} | `{Path(rt_rec['init_ckpt']).name}` | {curve_s} | "
            f"**{rt_rec['best_wr_pct']:.2f}%** (`{rt_rec['best_iterate']}`) | "
            f"`{rt_rec['best_paired_ci95_pct']}` | `{rt_rec['best_seat_skew_pp']:+.2f} pp` | {ok50} |"
        )

    cd = s5["critic_diagnostics"]
    hyg = s5["disk_hygiene"]
    lines.extend([
        "",
        "---",
        "",
        "## 5. Step 5 — Critic Diagnostics (`A_pre20`, `R7`) & Disk Hygiene",
        "",
        f"- **`main_s21_offside` `A_pre20` dV_net (`0-0 -> 0-1`):** `{cd['s21']['a_pre20_dv']:+.6f}` (`<= 0`: **{cd['s21']['a_pre20_dv'] <= 0.0}**)",
        f"- **`main_s21_offside` `R7` dV_net (`0-0 -> 0-1`):** `{cd['s21']['r7_dv']:+.6f}` (`<= 0`: **{cd['s21']['r7_dv'] <= 0.0}**)",
        f"- **Disk Cleanup:** pruned `{hyg['pruned_files']}` intermediate file(s) (`{hyg['pruned_gb']:.3f} GB` reclaimed); "
        f"kept `main_s21_offside.pt` + `rt_s21_*/best.pt` + `pool_offside_30/`; C: free `{hyg['c_drive_free_gb_end']:.2f} GB`.",
        "",
    ])
    return "\n".join(lines)


# =============================================================================
# Main Orchestrator
# =============================================================================

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Wave-2 s21_offside_specialist Offside Specialist Training & Superhuman Certification Pipeline."
    )
    ap.add_argument("--dry-run", action="store_true", help="CPU-only validation of pool_offside_30, PFSP weights, and train_v5 CLI; exits 0 without GPU.")
    ap.add_argument("--init-ckpt", type=str, default=DEFAULT_INIT_CKPT_REL, help="Init checkpoint (default: main_s19_search_v7.pt; overridable to s20).")
    ap.add_argument("--include-s20", action="store_true", help="Append existing s20 Offside checkpoints & re-normalize preserving 54.0/31.5/14.5%% split.")
    ap.add_argument("--updates", type=int, default=DEFAULT_UPDATES, help="Step 1 training updates (default: 500).")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Base RNG seed (default: 223001).")
    ap.add_argument("--redteam-updates", type=int, default=DEFAULT_REDTEAM_UPDATES, help="Step 4 mode=0 red-team updates (default: 500).")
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
    for c_nm, c_rel in REFERENCE_CHAMPIONS.items():
        cp = _resolve_path(c_rel)
        if not cp.is_file():
            raise FileNotFoundError(f"Missing reference champion {c_nm}: {cp}")

    # =========================================================================
    # STEP 0 — Curate `pool_offside_30`, Validate Unified PFSP Weights & CLI
    # =========================================================================
    log_root.mkdir(parents=True, exist_ok=True)
    campaign_log = log_root / "campaign.log"
    c_free_start = _c_free_gb()

    pool_spec = build_pool_offside_spec(include_s20=bool(args.include_s20), require_files_exist=True)
    pfsp_init_path = log_root / "pfsp_init_weights_s21_offside.json"
    pfsp_payload = write_and_validate_pfsp_init_json(pool_spec, pfsp_init_path)

    pool_dir = ckpt_root / "pool_offside_30"
    train_dir = ckpt_root / "main_s21_run"
    train_log = log_root / "train_s21_offside_specialist.log"
    main_s21_release = ckpt_root / "main_s21_offside.pt"

    train_cmd = build_train_s21_offside_cmd(
        init_ckpt=init_ckpt,
        pool_dir=pool_dir,
        pfsp_init_path=pfsp_init_path,
        save_dir=train_dir,
        log_file=train_log,
        updates=int(args.updates),
        seed=int(args.seed),
        data_dir=args.data_dir,
    )
    cli_check = validate_train_cmd_invariants(train_cmd, updates=int(args.updates), seed=int(args.seed))

    if args.dry_run:
        # CPU-only dry-run: do NOT create/touch `checkpoints_s21_offside/` or invoke GPU!
        # 1. Verify --include-s20 re-normalization math preserves exact 54.0 / 31.5 / 14.5% split
        sim_s20_spec = build_pool_offside_spec(
            include_s20=True,
            s20_override_specs=OPTIONAL_S20_OFFSIDE_SPECS,
            require_files_exist=False,
        )
        for grp, bud in GROUP_BUDGETS.items():
            assert abs(sim_s20_spec["group_totals"][grp] - bud) < 1e-6, (
                f"s20 renorm drifted group {grp}: {sim_s20_spec['group_totals'][grp]} != {bud}"
            )
        assert abs(sim_s20_spec["weight_sum"] - 1.0) < 1e-6

        # 2. Verify all 3 Step 4 red-team CLIs parse cleanly through rl.train_v5.parse_args
        rt_dry_cmds: Dict[str, List[str]] = {}
        for rt_nm, rt_mt, rt_init, rt_dpq, rt_off in (
            ("rt_s21_s1_main", 42000, main_s21_release, True, 101),
            ("rt_s21_s2_cross", 28000, cross_init, False, 102),
            ("rt_s21_s3_rush", 28000, rush_init, False, 103),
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
            assert int(rns.updates) == int(args.redteam_updates)
            rt_dry_cmds[rt_nm] = rcmd

        # 3. Verify `solve_route_minimax_lp` integration on synthetic Offside data
        synth_mat = {
            "audit_s1_main_s14": {"s21": 46.0, "s16": 55.5, "s18": 58.0, "s19": 64.5},
            "redteam_off100_s3_rush_s18": {"s21": 34.0, "s16": 32.5, "s18": 83.0, "s19": 18.5},
            "off100_s3_rush": {"s21": 36.0, "s16": 66.0, "s18": 29.5, "s19": 24.5},
            "r17_s3_tempo_jugg": {"s21": 18.0, "s16": 17.0, "s18": 6.0, "s19": 25.0},
        }
        synth_metrics = {
            "s21": {"dfa_ref_wr": 99.75, "r13_punisher_wr": 99.50, "m4_mean_wr": 97.20, "m4_worst_wr": 85.0, "a_pre20_dv": -0.0012, "r7_dv": -0.0008},
            "s16": {"dfa_ref_wr": 99.50, "r13_punisher_wr": 99.00, "m4_mean_wr": 94.40, "m4_worst_wr": 76.75, "a_pre20_dv": 0.0003, "r7_dv": -0.0005},
            "s18": {"dfa_ref_wr": 97.25, "r13_punisher_wr": 99.25, "m4_mean_wr": 96.79, "m4_worst_wr": 88.75, "a_pre20_dv": -0.0014, "r7_dv": -0.0007},
            "s19": {"dfa_ref_wr": 98.25, "r13_punisher_wr": 98.25, "m4_mean_wr": 94.42, "m4_worst_wr": 72.25, "a_pre20_dv": -0.0012, "r7_dv": -0.0004},
        }
        lp_smoke = solve_s21_offside_route_candidates(
            matrix_by_attacker=synth_mat,
            defender_metrics=synth_metrics,
        )
        assert lp_smoke["selected_strict_satisfied"] is True

        # 4. Verify frozen catalog has >= 46 opponents on disk right now
        frozen_catalog = _assemble_frozen_offside_catalog(pool_spec)
        assert len(frozen_catalog) >= 46

        dry_summary = {
            "dry_run": "PASS",
            "c_free_gb": c_free_start,
            "init_ckpt": str(init_ckpt),
            "pool_offside_30_count": pool_spec["pool_count"],
            "group_counts": pool_spec["group_counts"],
            "group_pcts": pool_spec["group_pcts"],
            "weight_sum": pool_spec["weight_sum"],
            "min_weight": pool_spec["min_weight"],
            "max_weight": pool_spec["max_weight"],
            "include_s20": bool(args.include_s20),
            "s20_added": pool_spec["s20_added"],
            "s20_renorm_smoke_pcts": sim_s20_spec["group_pcts"],
            "frozen_offside_matrix_count": len(frozen_catalog),
            "pfsp_init_weights_json": str(pfsp_init_path),
            "pfsp_validator_passed": True,
            "cli_invariants": cli_check,
            "lp_smoke_selected": lp_smoke["selected_key"],
            "lp_smoke_weights": lp_smoke["selected_weights"],
            "redteam_updates": int(args.redteam_updates),
            "redteam_cli_validated": sorted(rt_dry_cmds.keys()),
            "train_cmd_list": train_cmd,
            "train_cmd_str": _format_cmd_shell(train_cmd),
        }
        print(json.dumps(dry_summary, indent=2))
        return 0

    # Real run: create checkpoint dirs & hardlink `pool_offside_30`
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
        "group_pcts": pool_spec["group_pcts"],
        "pfsp_init_path": str(pfsp_init_path),
    })
    _log(
        f"Step 0 complete | C: free={c_free_start:.2f} GB | pool={pool_spec['pool_count']} hardlinks "
        f"(Macro={pool_spec['group_pcts']['macro']:.1f}%, Rusher={pool_spec['group_pcts']['rusher']:.1f}%, "
        f"Cross/Tempo={pool_spec['group_pcts']['cross_tempo']:.1f}%, s20_added={pool_spec['s20_added']}) | "
        f"PFSP unified JSON validated -> {pfsp_init_path}",
        campaign_log,
    )

    offside_map = resolve_map_paths(["offside"], maps_dir=str(Path(args.data_dir) / "maps"))
    sel_iterates = _select_checkpoint_iterates(int(args.updates))
    rt_iterates = _redteam_iterates(int(args.redteam_updates))

    # =========================================================================
    # STEP 1 — Train `s21_offside_specialist` (100% Offside, mode=35, 500u @ 42k)
    # =========================================================================
    train_meta_path = log_root / "step1_train_meta.json"
    if _done_marker(log_root, "step1_train").is_file() and train_meta_path.is_file():
        step1_meta = json.loads(train_meta_path.read_text(encoding="utf-8"))
    else:
        _log(
            f"=== STEP 1: Training s21_offside_specialist ({args.updates}u, 100% Offside, mode=35, "
            f"max_ticks=42000, unified 8-slot PFSP, Search 12+12=24 roots max_per_map=12) ===",
            campaign_log,
        )
        t_wall = _run_cmd(train_cmd, label="train:s21_offside_specialist")
        search_telem = parse_s21_search_telemetry(train_log, metrics_jsonl=train_dir / "train_metrics.jsonl")
        if search_telem["nan_lines"] != 0:
            raise RuntimeError(f"Non-zero NaN lines ({search_telem['nan_lines']}) detected in {train_log}!")
        step1_meta = {
            "updates": int(args.updates),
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
        f"(mean roots={st_t.get('mean_total_roots')}: SP={st_t.get('mean_sp_roots')}, PFSP={st_t.get('mean_pfsp_roots')}) | "
        f"Q_spread={st_t.get('q_spread_mean_avg')} | KL={st_t.get('kl_before_avg')}->{st_t.get('kl_after_avg')} | "
        f"PtrKL={st_t.get('ptr_kl_before_avg')}->{st_t.get('ptr_kl_after_avg')} | NaNs={st_t.get('nan_lines')}",
        campaign_log,
    )

    # =========================================================================
    # STEP 2 — Checkpoint Selection (`{u300, u400, u500}`): Offside Full 9,800g
    #          + 200g Mirrored @ 42k vs Top-10 Offside Threats -> Promote Winner
    # =========================================================================
    step2_path = log_root / "step2_ckpt_selection.json"
    if _done_marker(log_root, "step2_ckpt_select").is_file() and step2_path.is_file() and main_s21_release.is_file():
        step2_sel = json.loads(step2_path.read_text(encoding="utf-8"))
    else:
        _log(
            f"=== STEP 2: Checkpoint Selection across {['u'+str(u) for u in sel_iterates]} "
            f"(Offside Full 9,800g + 200g mirrored @ 42k vs Top-10 Offside threats) ===",
            campaign_log,
        )
        frozen_catalog = _assemble_frozen_offside_catalog(pool_spec)
        top10_names = [nm for nm in TOP10_OFFSIDE_SELECTION_THREATS if nm in frozen_catalog]
        top10_roles = classify_attackers_by_role(top10_names)
        top10_rushers = {top10_names[i] for i in top10_roles["rusher_cols"]}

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
            tj_rec = m4_by_lbl.get("r17_s3_tempo_jugg") or {}
            off_sum["r17_s3_tempo_jugg_wr"] = float(tj_rec.get("score_pct", tj_rec.get("wr_pct", 0.0)))
            cand_records[it_lbl] = {
                "ckpt": str(ck_p),
                "offside_full_json": str(off_json_p),
                "offside_full": off_sum,
            }
            for j, opp_nm in enumerate(top10_names):
                h2h_pairs_s2.append({
                    "label": f"{it_lbl}__{opp_nm}",
                    "ckpt_a": str(frozen_catalog[opp_nm]),
                    "ckpt_b": str(ck_p),
                    "map_paths": list(offside_map),
                    "n_games": 200,
                    "batch_size": 100,
                    "max_ticks": 42000,
                    "seed": int(args.seed) + 300 + idx_u * 50 + j,
                })

        top10_h2h_all = run_h2h_chunked(
            h2h_pairs_s2, work_dir=log_root / "h2h", tag="step2_top10_select",
            data_dir=args.data_dir, log_file=campaign_log,
        )

        def _rank_key(it_lbl: str) -> Tuple[int, int, float, float, float, float]:
            rec = cand_records[it_lbl]
            off = rec["offside_full"]
            core_strict = int(
                float(off["dfa_ref_wr"]) >= LP_MIN_DFAREF_PCT
                and float(off["r13_punisher_wr"]) >= 98.5
                and float(off["m4_mean_wr"]) >= LP_MIN_M4_MEAN_PCT
                and float(off["m4_worst_wr"]) >= 75.0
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
                float(rec["top10_worst_wr_pct"]),
                float(rec["top10_worst_rusher_wr_pct"]),
                float(rec["top10_mean_wr_pct"]),
                -float(off["m4_mean_wr"]),
            )

        for it_lbl in cand_records:
            opp_wrs = {opp_nm: round(float(top10_h2h_all[f"{it_lbl}__{opp_nm}"]["wr_pct"]), 2) for opp_nm in top10_names}
            opp_det = {opp_nm: top10_h2h_all[f"{it_lbl}__{opp_nm}"] for opp_nm in top10_names}
            worst_opp = max(opp_wrs, key=lambda k: opp_wrs[k])
            rush_wrs = {k: v for k, v in opp_wrs.items() if k in top10_rushers}
            worst_rush = max(rush_wrs, key=lambda k: rush_wrs[k]) if rush_wrs else worst_opp
            cand_records[it_lbl].update({
                "top10_wrs": opp_wrs,
                "top10_h2h": opp_det,
                "top10_worst_opp": worst_opp,
                "top10_worst_wr_pct": float(opp_wrs[worst_opp]),
                "top10_worst_rusher": worst_rush,
                "top10_worst_rusher_wr_pct": float(rush_wrs[worst_rush]) if rush_wrs else float(opp_wrs[worst_opp]),
                "top10_mean_wr_pct": round(sum(opp_wrs.values()) / max(len(opp_wrs), 1), 2),
            })

        winner_it = min(cand_records.keys(), key=_rank_key)
        shutil.copy2(iter_ckpts[winner_it], main_s21_release)
        step2_sel = {
            "evaluated_iterates": list(cand_records.keys()),
            "top10_threats": top10_names,
            "candidates": cand_records,
            "selected_iterate": winner_it,
            "selected_source_ckpt": str(iter_ckpts[winner_it]),
            "promoted_ckpt": str(main_s21_release),
            "selected_offside_full": cand_records[winner_it]["offside_full"],
        }
        _write_json_atomic(step2_path, step2_sel)
        _mark_done(log_root, "step2_ckpt_select", {
            "selected_iterate": winner_it,
            "promoted_ckpt": str(main_s21_release),
            "top10_worst_wr_pct": cand_records[winner_it]["top10_worst_wr_pct"],
        })

    w_it = step2_sel["selected_iterate"]
    w_off = step2_sel["selected_offside_full"]
    _log(
        f"Step 2 complete: PROMOTED `{w_it}` -> {main_s21_release} | "
        f"DfaRef={w_off['dfa_ref_wr']:.2f}%, R13P={w_off['r13_punisher_wr']:.2f}%, "
        f"M4={w_off['m4_mean_wr']:.2f}% (worst={w_off['m4_worst_wr']:.2f}%), M5={w_off['m5_passed_count']}/3 | "
        f"Top-10 worst={step2_sel['candidates'][w_it]['top10_worst_wr_pct']:.2f}% "
        f"({step2_sel['candidates'][w_it]['top10_worst_opp']}), "
        f"rusher_worst={step2_sel['candidates'][w_it]['top10_worst_rusher_wr_pct']:.2f}%",
        campaign_log,
    )

    # =========================================================================
    # STEP 3 — Critic Diagnostics (`A_pre20`, `R7`) + Full 50+ Frozen Offside
    #          Matrix (`100-200g` @ `42k`) + `solve_route_minimax_lp` Comparison
    # =========================================================================
    diag_critic_path = log_root / "diagnostics_critic.json"
    if not _done_marker(log_root, "step3a_critic_diag").is_file() or not diag_critic_path.is_file():
        _log("=== STEP 3A: Critic Diagnostics (`A_pre20`, `R7`) for s21 + {s16, s18, s19} ===", campaign_log)
        diag_job = log_root / "diag_critic_job.json"
        _write_json_atomic(diag_job, {
            "data_dir": args.data_dir,
            "long4_archive": LONG4_ARCHIVE_REL,
            "out_json": str(diag_critic_path),
            "checkpoints": {
                "main_s21_offside": str(main_s21_release),
                "main_s16_search_v4": str(_resolve_path(REFERENCE_CHAMPIONS["s16"])),
                "main_s18_search_v6": str(_resolve_path(REFERENCE_CHAMPIONS["s18"])),
                "main_s19_search_v7": str(_resolve_path(REFERENCE_CHAMPIONS["s19"])),
            },
        })
        _run_cmd(
            [PY_EXE, str(REPO_ROOT / "scripts" / "run_phase2_search_ab.py"), "--diag-worker-json", str(diag_job)],
            log_path=log_root / "diagnostics_critic.log",
            label="diagnostics:critic_s21",
        )
        _mark_done(log_root, "step3a_critic_diag", {"out_json": str(diag_critic_path)})

    diag_critic_raw = json.loads(diag_critic_path.read_text(encoding="utf-8"))
    critic_by_def: Dict[str, Dict[str, float]] = {}
    for d_key, canon_nm in REFERENCE_CANONICAL_NAMES.items():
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

    step3_path = log_root / "step3_matrix_and_lp.json"
    if _done_marker(log_root, "step3_matrix_lp").is_file() and step3_path.is_file():
        step3_res = json.loads(step3_path.read_text(encoding="utf-8"))
    else:
        frozen_catalog = _assemble_frozen_offside_catalog(pool_spec)
        frozen_names = sorted(frozen_catalog.keys())
        _log(
            f"=== STEP 3B: Full {len(frozen_names)}-Opponent Frozen Offside Matrix (100-200g mirrored @ 42k) "
            f"+ Multi-Constraint Minimax LP (`solve_route_minimax_lp`) ===",
            campaign_log,
        )
        ref_matrix, ref_bench = _load_reference_offside_metadata()

        # Reuse Step 2's already-evaluated 200g @ 42k Top-10 results for promoted winner `s21`
        s21_cached_top10 = dict((step2_sel["candidates"][w_it].get("top10_h2h") or {}))
        matrix_pairs: List[Dict[str, Any]] = []
        p_idx = 0
        for opp_nm in frozen_names:
            ng = 200 if opp_nm in HIGH_THREAT_200G_OFFSIDE else 100
            if opp_nm not in s21_cached_top10:
                matrix_pairs.append({
                    "label": f"s21__{opp_nm}",
                    "ckpt_a": str(frozen_catalog[opp_nm]),
                    "ckpt_b": str(main_s21_release),
                    "map_paths": list(offside_map),
                    "n_games": ng,
                    "batch_size": 100,
                    "max_ticks": 42000,
                    "seed": int(args.seed) + 1000 + p_idx,
                })
                p_idx += 1
            for ref_d in ("s16", "s18", "s19"):
                if opp_nm in ref_matrix and ref_d in ref_matrix[opp_nm]:
                    continue
                matrix_pairs.append({
                    "label": f"{ref_d}__{opp_nm}",
                    "ckpt_a": str(frozen_catalog[opp_nm]),
                    "ckpt_b": str(_resolve_path(REFERENCE_CHAMPIONS[ref_d])),
                    "map_paths": list(offside_map),
                    "n_games": ng,
                    "batch_size": 100,
                    "max_ticks": 42000,
                    "seed": int(args.seed) + 1500 + p_idx,
                })
                p_idx += 1

        _log(f"Evaluating {len(matrix_pairs)} Offside matrix H2H pair(s) @ 42k...", campaign_log)
        new_mat_h2h = run_h2h_chunked(
            matrix_pairs, work_dir=log_root / "h2h", tag="step3_frozen_matrix_42k",
            data_dir=args.data_dir, log_file=campaign_log,
        )

        # Assemble complete 4 x N matrix: M[attacker][defender] = attacker WR (%)
        matrix_4xn: Dict[str, Dict[str, float]] = {}
        s21_h2h_details: Dict[str, Any] = {}
        for opp_nm in frozen_names:
            row: Dict[str, float] = {}
            if opp_nm in s21_cached_top10:
                s21_rec = s21_cached_top10[opp_nm]
            else:
                s21_rec = new_mat_h2h[f"s21__{opp_nm}"]
            s21_h2h_details[opp_nm] = s21_rec
            row["s21"] = round(float(s21_rec["wr_pct"]), 2)
            for ref_d in ("s16", "s18", "s19"):
                if opp_nm in ref_matrix and ref_d in ref_matrix[opp_nm]:
                    row[ref_d] = round(float(ref_matrix[opp_nm][ref_d]), 2)
                else:
                    row[ref_d] = round(float(new_mat_h2h[f"{ref_d}__{opp_nm}"]["wr_pct"]), 2)
            matrix_4xn[opp_nm] = row

        defender_metrics: Dict[str, Dict[str, float]] = {
            "s21": {
                "dfa_ref_wr": float(w_off["dfa_ref_wr"]),
                "r13_punisher_wr": float(w_off["r13_punisher_wr"]),
                "m4_mean_wr": float(w_off["m4_mean_wr"]),
                "m4_worst_wr": float(w_off["m4_worst_wr"]),
                **critic_by_def["s21"],
            },
            **{
                ref_d: {**ref_bench[ref_d], **critic_by_def[ref_d]}
                for ref_d in ("s16", "s18", "s19")
            },
        }

        lp_comp = solve_s21_offside_route_candidates(
            matrix_by_attacker=matrix_4xn,
            defender_metrics=defender_metrics,
            attacker_names=frozen_names,
        )
        s21_wrs = {opp: matrix_4xn[opp]["s21"] for opp in frozen_names}
        s21_worst_opp = max(s21_wrs, key=lambda k: s21_wrs[k])

        step3_res = {
            "frozen_attacker_count": len(frozen_names),
            "frozen_attackers": frozen_names,
            "new_pairs_evaluated": len(matrix_pairs),
            "defender_metrics": defender_metrics,
            "matrix_4xn": matrix_4xn,
            "s21_offside_wrs": s21_wrs,
            "s21_worst_opp": s21_worst_opp,
            "s21_worst_wr_pct": float(s21_wrs[s21_worst_opp]),
            "s21_mean_wr_pct": round(sum(s21_wrs.values()) / len(s21_wrs), 2),
            "s21_h2h_details": s21_h2h_details,
            "lp_comparison": lp_comp,
        }
        _write_json_atomic(step3_path, step3_res)
        _mark_done(log_root, "step3_matrix_lp", {
            "attacker_count": len(frozen_names),
            "selected_key": lp_comp["selected_key"],
            "selected_weights": lp_comp["selected_weights"],
            "selected_minimax_wr_pct": lp_comp["selected_minimax_wr_pct"],
        })

    lp_c = step3_res["lp_comparison"]
    winning_route_weights: Dict[str, float] = dict(lp_c["selected_weights"])
    _log(
        f"Step 3 complete ({step3_res['frozen_attacker_count']} frozen opponents): "
        f"solo s21 worst={step3_res['s21_worst_wr_pct']:.2f}% ({step3_res['s21_worst_opp']}, mean={step3_res['s21_mean_wr_pct']:.2f}%) | "
        f"SELECTED ROUTE `{lp_c['selected_key']}` -> {winning_route_weights} "
        f"(minimax={lp_c['selected_minimax_wr_pct']:.2f}% via {lp_c['selected_worst_attacker']}, "
        f"worst_rusher={lp_c['selected_worst_rusher_wr_pct']:.2f}% via {lp_c['selected_worst_rusher']}, "
        f"strict_ok={lp_c['selected_strict_satisfied']})",
        campaign_log,
    )

    # =========================================================================
    # STEP 4 — TRUE SUPERHUMAN `500u` `mode=0` (`512/512`, ZERO Bots!) Red-Team
    #          Attacking the Winning Offside Route -> Target `<= 50.0%`
    # =========================================================================
    step4_path = log_root / "step4_mode0_redteam.json"
    target_route_dir = ckpt_root / "target_route_offside"
    if _done_marker(log_root, "step4_redteam").is_file() and step4_path.is_file():
        step4_rt = json.loads(step4_path.read_text(encoding="utf-8"))
    else:
        _log(
            f"=== STEP 4: True Superhuman {args.redteam_updates}u mode=0 (512/512, ZERO Bots!) "
            f"Red-Team vs Winning Offside Route {winning_route_weights} ===",
            campaign_log,
        )
        defender_ckpt_map: Dict[str, Path] = {
            "s21": main_s21_release,
            "s16": _resolve_path(REFERENCE_CHAMPIONS["s16"]),
            "s18": _resolve_path(REFERENCE_CHAMPIONS["s18"]),
            "s19": _resolve_path(REFERENCE_CHAMPIONS["s19"]),
        }
        active_defs = sorted(d for d, w in winning_route_weights.items() if float(w) > 1e-9)
        target_route_dir.mkdir(parents=True, exist_ok=True)
        wanted_defs = {f"{REFERENCE_CANONICAL_NAMES[d]}.pt" for d in active_defs}
        for old in target_route_dir.glob("*.pt"):
            if old.name not in wanted_defs:
                old.unlink()
        for d in active_defs:
            _link_or_copy(defender_ckpt_map[d], target_route_dir / f"{REFERENCE_CANONICAL_NAMES[d]}.pt")

        if len(active_defs) == 1:
            rt_pfsp_mode = "uniform"
            rt_pfsp_ksim = 1
            rt_iw_path: Optional[Path] = None
            eff_pfsp_probs = {REFERENCE_CANONICAL_NAMES[active_defs[0]]: 1.0}
        else:
            canon_target = {REFERENCE_CANONICAL_NAMES[d]: float(winning_route_weights[d]) for d in active_defs}
            raw_w, eff_pfsp_probs = compute_exact_nash_raw_weights(canon_target)
            rt_pfsp_mode = "nash"
            rt_pfsp_ksim = 8
            rt_iw_path = log_root / "pfsp_redteam_target_offside_route.json"
            _write_json_atomic(rt_iw_path, {
                "schema": "v5_pfsp_init_weights_v1",
                "created_utc": _utc_now(),
                "description": f"Exact inverse-mix Nash weights for mode=0 red-team vs winning Offside route {winning_route_weights}.",
                "weights": raw_w,
            })

        rt_specs = (
            {
                "name": "rt_s21_s1_main",
                "max_ticks": 42000,
                "init_ckpt": main_s21_release,
                "dpq_ltc": True,
                "seed": int(args.seed) + 5001,
            },
            {
                "name": "rt_s21_s2_cross",
                "max_ticks": 28000,
                "init_ckpt": cross_init,
                "dpq_ltc": False,
                "seed": int(args.seed) + 5002,
            },
            {
                "name": "rt_s21_s3_rush",
                "max_ticks": 28000,
                "init_ckpt": rush_init,
                "dpq_ltc": False,
                "seed": int(args.seed) + 5003,
            },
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
                _log(
                    f"Training `{nm}` (mode=0, 512/512 ZERO bots, {args.redteam_updates}u, "
                    f"max_ticks={sp['max_ticks']}, init={sp['init_ckpt'].name}, pfsp={rt_pfsp_mode})...",
                    campaign_log,
                )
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
                    pfsp_mode=rt_pfsp_mode,
                    pfsp_k_sim=rt_pfsp_ksim,
                    pfsp_init_weights_json=rt_iw_path,
                    data_dir=args.data_dir,
                )
                train_wall_s = _run_cmd(cmd, label=f"redteam:{nm}:{args.redteam_updates}u")
                _log(f"[{nm}] Training finished in {train_wall_s:.1f}s", campaign_log)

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
                    for d_i, d_nm in enumerate(active_defs):
                        eval_pairs.append({
                            "label": f"{nm}:u{u}__vs__{d_nm}",
                            "ckpt_a": str(p_u),
                            "ckpt_b": str(defender_ckpt_map[d_nm]),
                            "map_paths": list(offside_map),
                            "n_games": 200,
                            "batch_size": 100,
                            "max_ticks": int(sp["max_ticks"]),
                            "seed": int(args.seed) + 6000 + r_i * 200 + (u // 100) * 10 + d_i,
                        })
                h2h_rt = run_h2h_chunked(
                    eval_pairs, work_dir=log_root / "h2h", tag=f"rt_{nm}",
                    data_dir=args.data_dir, log_file=campaign_log,
                )
                iter_map: Dict[str, Any] = {}
                for u in rt_iterates:
                    per_d = {d_nm: h2h_rt[f"{nm}:u{u}__vs__{d_nm}"] for d_nm in active_defs}
                    iter_map[f"u{u}"] = combine_weighted_h2h(per_d, winning_route_weights, flip_perspective=False)
                best_it = max(iter_map, key=lambda k: float(iter_map[k]["wr_pct"]))
                shutil.copy2(iter_paths_rt[best_it], best_pt)
                rec = {
                    "name": nm,
                    "mode": 0,
                    "updates": int(args.redteam_updates),
                    "max_ticks": int(sp["max_ticks"]),
                    "init_ckpt": str(sp["init_ckpt"]),
                    "dpq_ltc": bool(sp["dpq_ltc"]),
                    "seed": int(sp["seed"]),
                    "target_route_weights": dict(winning_route_weights),
                    "eff_pfsp_probs": eff_pfsp_probs,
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
                _log(
                    f"[{nm}] Iterates: "
                    + " | ".join(f"{k}={iter_map[k]['wr_pct']:.2f}%" for k in iter_map)
                    + f" -> BEST={best_it} ({rec['best_wr_pct']:.2f}%, <=50%:{rec['passed_superhuman_le_50']})",
                    campaign_log,
                )
            rt_results[nm] = json.loads(rt_eval_p.read_text(encoding="utf-8"))

        worst_rt_nm = max(rt_results, key=lambda k: float(rt_results[k]["best_wr_pct"]))
        worst_rt_wr = float(rt_results[worst_rt_nm]["best_wr_pct"])
        step4_rt = {
            "target_route_key": lp_c["selected_key"],
            "target_route_weights": dict(winning_route_weights),
            "eff_pfsp_probs": eff_pfsp_probs,
            "redteam_updates": int(args.redteam_updates),
            "exploiters": rt_results,
            "worst_redteam_name": worst_rt_nm,
            "worst_redteam_wr_pct": worst_rt_wr,
            "superhuman_target_pct": SUPERHUMAN_REDTEAM_TARGET_PCT,
            "superhuman_all_le_50_passed": bool(worst_rt_wr <= SUPERHUMAN_REDTEAM_TARGET_PCT),
            "dual_layer_all_le_68_passed": bool(worst_rt_wr <= DUAL_LAYER_REDTEAM_CAP_PCT),
        }
        _write_json_atomic(step4_path, step4_rt)
        _mark_done(log_root, "step4_redteam", {
            "worst_redteam_name": worst_rt_nm,
            "worst_redteam_wr_pct": worst_rt_wr,
            "superhuman_all_le_50_passed": step4_rt["superhuman_all_le_50_passed"],
        })

    _log(
        f"Step 4 Red-Team complete: "
        + " | ".join(f"{k}={v['best_wr_pct']:.2f}% ({v['best_iterate']})" for k, v in step4_rt["exploiters"].items())
        + f" | worst={step4_rt['worst_redteam_wr_pct']:.2f}% ({step4_rt['worst_redteam_name']}) "
        + f"| <=50% PASS={step4_rt['superhuman_all_le_50_passed']}",
        campaign_log,
    )

    # =========================================================================
    # STEP 5 — Critic Diagnostics Summary, Disk Cleanup, summary.json & Report
    # =========================================================================
    pruned_files, pruned_bytes = 0, 0
    if not args.skip_prune:
        if target_route_dir.is_dir():
            for f in target_route_dir.rglob("*"):
                if f.is_file():
                    pruned_files += 1
                    pruned_bytes += f.stat().st_size
            shutil.rmtree(target_route_dir, ignore_errors=True)
        if train_dir.is_dir() and main_s21_release.is_file():
            for pat in ("ckpt_u*.pt", "latest.pt"):
                for f in train_dir.glob(pat):
                    pruned_files += 1
                    pruned_bytes += f.stat().st_size
                    f.unlink()
        for sd in sorted(ckpt_root.glob("rt_s21_*")):
            if sd.is_dir() and (sd / "best.pt").is_file():
                for pat in ("ckpt_u*.pt", "latest.pt"):
                    for f in sd.glob(pat):
                        pruned_files += 1
                        pruned_bytes += f.stat().st_size
                        f.unlink()

    c_free_end = _c_free_gb()
    total_wall_s = round(time.perf_counter() - t_campaign_start, 2)
    summary_path = log_root / "summary.json"

    summary: Dict[str, Any] = {
        "schema": "v5_s21_offside_specialist_certification_v1",
        "timestamp_utc": _utc_now(),
        "total_wall_s": total_wall_s,
        "config": {
            "init_ckpt": str(init_ckpt),
            "release_ckpt": str(main_s21_release),
            "include_s20": bool(args.include_s20),
            "updates": int(args.updates),
            "seed": int(args.seed),
            "redteam_updates": int(args.redteam_updates),
            "summary_json": str(summary_path),
            "report_md": str(report_md_path),
        },
        "step0_setup": {
            "c_free_gb_start": c_free_start,
            "pool_dir": str(pool_dir),
            "pool_count": pool_spec["pool_count"],
            "pool_names": pool_spec["pool_names"],
            "group_counts": pool_spec["group_counts"],
            "group_pcts": pool_spec["group_pcts"],
            "s20_added": pool_spec["s20_added"],
            "pfsp_init_path": str(pfsp_init_path),
            "pfsp_weights": pfsp_payload["weights"],
        },
        "step1_training": step1_meta,
        "step2_ckpt_selection": step2_sel,
        "step3_matrix_and_lp": step3_res,
        "step4_mode0_redteam": step4_rt,
        "step5_critic_and_hygiene": {
            "critic_diagnostics_json": str(diag_critic_path),
            "critic_diagnostics": critic_by_def,
            "a_pre20_passed": bool(critic_by_def["s21"]["a_pre20_dv"] <= 0.0),
            "r7_passed": bool(critic_by_def["s21"]["r7_dv"] <= 0.0),
            "disk_hygiene": {
                "pruned_files": pruned_files,
                "pruned_gb": round(pruned_bytes / (1024 ** 3), 3),
                "c_drive_free_gb_start": c_free_start,
                "c_drive_free_gb_end": c_free_end,
                "retained_artifacts": [
                    str(main_s21_release),
                    *[str(ckpt_root / nm / "best.pt") for nm in ("rt_s21_s1_main", "rt_s21_s2_cross", "rt_s21_s3_rush")],
                    str(pool_dir),
                ],
            },
        },
    }
    _write_json_atomic(summary_path, summary)

    report_md_path.parent.mkdir(parents=True, exist_ok=True)
    report_md_path.write_text(render_s21_report_md(summary), encoding="utf-8")
    _mark_done(log_root, "step5_report_cleanup", {
        "summary_json": str(summary_path),
        "report_md": str(report_md_path),
        "pruned_files": pruned_files,
    })
    _log(
        f"=== S21 OFFSIDE SPECIALIST CERTIFICATION COMPLETE === "
        f"wall={total_wall_s:.1f}s | promoted={main_s21_release} ({w_it}) | "
        f"route={lp_c['selected_key']} {winning_route_weights} | "
        f"rt_worst={step4_rt['worst_redteam_wr_pct']:.2f}% (<=50%:{step4_rt['superhuman_all_le_50_passed']}) | "
        f"A_pre20={critic_by_def['s21']['a_pre20_dv']:+.6f} R7={critic_by_def['s21']['r7_dv']:+.6f} | "
        f"summary={summary_path} | report={report_md_path}",
        campaign_log,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
