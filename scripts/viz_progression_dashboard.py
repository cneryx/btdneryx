#!/usr/bin/env python3
"""Publication-grade Dark-Theme CPU-only Progression & Portfolio Dashboard.

Parses real committed R8-R16 (and optional R17/R18) JSON logs and renders four
supersampled anti-aliased dark-theme PNG charts into ``docs/charts/`` using only
Pillow and NumPy (zero GPU usage, zero matplotlib dependency).

Generated charts:
  1. exploitability_trajectory.png
  2. multimap_v4_heatmap.png
  3. portfolio_matrix.png (plus <gen>_portfolio_matrix.png, e.g. r16_portfolio_matrix.png)
  4. generation_summary_cards.png
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont


# ---------------------------------------------------------------------------
# Color Palette & Colormaps (Dark-Theme Editorial Scientific Palette)
# ---------------------------------------------------------------------------

BG_OUTER = (11, 15, 25)          # #0B0F19 obsidian navy
BG_PANEL = (17, 24, 39)          # #111827 slate-900 panel
BG_PANEL_ELEV = (24, 34, 52)     # #182234 elevated card
BG_SUBTLE = (15, 21, 34)         # #0F1522 subtle band tint
BORDER_SUBTLE = (38, 50, 72)     # #263248
BORDER_STRONG = (71, 85, 105)    # #475569
GRID_LINE = (26, 35, 52)         # #1A2334
GRID_MAJOR = (40, 52, 74)        # #28344A

TEXT_PRIMARY = (241, 245, 249)   # #F1F5F9
TEXT_SECONDARY = (168, 184, 208) # #A8B8D0
TEXT_MUTED = (116, 134, 160)     # #7486A0
TEXT_DARK = (11, 15, 25)         # #0B0F19 (for bright fills)

BLUE_BRIGHT = (96, 165, 250)     # #60A5FA
BLUE_MAIN = (59, 130, 246)       # #3B82F6
BLUE_BG = (23, 37, 68)           # #172544

CYAN_BRIGHT = (34, 211, 238)     # #22D3EE
CYAN_BG = (14, 46, 58)           # #0E2E3A

TEAL_BRIGHT = (45, 212, 191)     # #2DD4BF
TEAL_MAIN = (20, 184, 166)       # #14B8A6
TEAL_BG = (15, 46, 46)           # #0F2E2E

EMERALD_BRIGHT = (52, 211, 153)  # #34D399
EMERALD = (16, 185, 129)         # #10B981
EMERALD_BG = (14, 46, 38)        # #0E2E26

AMBER_BRIGHT = (251, 191, 36)    # #FBBF24
AMBER_MAIN = (245, 158, 11)      # #F59E0B
AMBER_BG = (54, 38, 15)          # #36260F
GOLD_BORDER = (245, 158, 11)     # #F59E0B

CRIMSON_BRIGHT = (248, 113, 113) # #F87171
CRIMSON = (239, 68, 68)          # #EF4444
ROSE_BG = (60, 24, 30)           # #3C181E

VIOLET_BRIGHT = (167, 139, 250)  # #A78BFA
VIOLET = (139, 92, 246)          # #8B5CF6
VIOLET_BG = (42, 28, 72)         # #2A1C48

SLATE_CELL = (30, 41, 59)        # #1E293B
SLATE_MID = (51, 65, 85)         # #334155

GEN_ACCENT_PALETTE: List[Tuple[int, int, int]] = [
    (148, 163, 184),  # R11 - Slate
    (56, 189, 248),   # R12 - Sky
    (96, 165, 250),   # R13 - Blue
    (167, 139, 250),  # R14 - Violet
    (251, 191, 36),   # R15 - Amber
    (52, 211, 153),   # R16 - Emerald
    (34, 211, 238),   # R17 - Cyan
    (244, 114, 182),  # R18 - Pink
]

OOD9_MAPS: List[str] = [
    "indoor_pools",
    "off_piste",
    "zen_garden",
    "mountain_pass",
    "hydro_dam",
    "shipwreck",
    "yin_yang",
    "battle_river",
    "bloon_circles",
]

MODEL_SHORT_TAGS: Dict[str, str] = {
    "r11_g1_s2": "R11 (Gen 2) Apex",
    "r12_s1": "R12 (Gen 3) Main",
    "r12_s2": "R12 (Gen 3) Apex",
    "r13_s1_gen": "R13 (Gen 4) Apex",
    "r13_s2_jugg": "R13 (Gen 4) Jugg",
    "r13_s3_tempo": "R13 (Gen 4) Tempo",
    "r14_s1_gen": "R14 (Gen 5) Apex",
    "r14_s2_jugg": "R14 (Gen 5) Jugg",
    "r14_s3_tempo": "R14 (Gen 5) Tempo",
    "r14_s4_early": "R14 (Gen 5) Early",
    "r15_s1_gen": "R15 (Gen 6) Apex",
    "r15_s2_jugg": "R15 (Gen 6) Jugg",
    "r15_s3_tempo": "R15 (Gen 6) Tempo",
    "r15_s4_early": "R15 (Gen 6) Early",
    "r16_s1_gen": "R16 (Gen 7) Default",
    "r16_s2_moab": "R16 (Gen 7) MOAB",
    "r16_s3_tempo": "R16 (Gen 7) Tempo",
    "r16_s4_early": "R16 (Gen 7) Early",
    "r16_s5_counter_a": "R16 (Gen 7) Cnt-A",
    "r16_s6_counter_b": "R16 (Gen 7) Cnt-B",
    "r17_s1_gen": "R17 (Gen 8) Default",
    "r17_s2_moab": "R17 (Gen 8) MOAB",
    "r18_s1_gen": "R18 (Gen 9) Default",
}


def _interp_stops(val: float, stops: Sequence[Tuple[float, Tuple[int, int, int]]]) -> Tuple[int, int, int]:
    v = max(stops[0][0], min(stops[-1][0], float(val)))
    for i in range(len(stops) - 1):
        x0, c0 = stops[i]
        x1, c1 = stops[i + 1]
        if v <= x1 or i == len(stops) - 2:
            t = 0.0 if x1 == x0 else (v - x0) / (x1 - x0)
            return (
                int(round(c0[0] + t * (c1[0] - c0[0]))),
                int(round(c0[1] + t * (c1[1] - c0[1]))),
                int(round(c0[2] + t * (c1[2] - c0[2]))),
            )
    return stops[-1][1]


def cmap_wr_dark(wr_pct: float) -> Tuple[int, int, int]:
    """Perceptually smooth dark-theme Red -> Amber -> Olive -> Emerald ramp for 0-100% WR."""
    stops = [
        (0.0, (118, 24, 29)),     # deep burgundy
        (25.0, (175, 34, 38)),    # crimson
        (48.0, (182, 88, 16)),    # burnt amber
        (68.0, (178, 128, 14)),   # golden ochre
        (82.0, (32, 124, 72)),    # forest green
        (93.0, (16, 142, 102)),   # rich emerald
        (100.0, (6, 98, 74)),     # jewel emerald
    ]
    return _interp_stops(wr_pct, stops)


def cmap_payoff_dark(wr_pct: float) -> Tuple[int, int, int]:
    """Dark-theme diverging Crimson (0%) -> Neutral Slate (50%) -> Royal Cobalt (100%)."""
    stops = [
        (0.0, (153, 27, 27)),     # deep crimson
        (20.0, (204, 42, 46)),    # crimson
        (38.0, (116, 46, 56)),    # muted rose-slate
        (50.0, (44, 56, 78)),     # neutral dark slate
        (62.0, (36, 76, 134)),    # muted steel blue
        (80.0, (37, 99, 218)),    # royal blue
        (100.0, (29, 78, 216)),   # deep cobalt
    ]
    return _interp_stops(wr_pct, stops)


def auto_text_color(rgb: Tuple[int, int, int]) -> Tuple[int, int, int]:
    """WCAG relative luminance selector for crisp cell text contrast."""
    def _lin(c: int) -> float:
        x = c / 255.0
        return x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4
    lum = 0.2126 * _lin(rgb[0]) + 0.7152 * _lin(rgb[1]) + 0.0722 * _lin(rgb[2])
    return TEXT_PRIMARY if lum < 0.38 else TEXT_DARK


# ---------------------------------------------------------------------------
# Math Utilities (Exact Pure-NumPy Simplex Minimax LP & Wilson 95% CI)
# ---------------------------------------------------------------------------

def solve_deploy_minimax_lp(matrix: np.ndarray) -> Tuple[float, np.ndarray, float]:
    """Solve exact asymmetric minimax LP: min_{x in Delta} max_i (A x)_i."""
    A = np.asarray(matrix, dtype=np.float64)
    if A.ndim != 2 or A.shape[0] == 0 or A.shape[1] == 0:
        raise ValueError(f"Expected non-empty 2D payoff matrix, got shape {A.shape}")
    m, n = A.shape
    if n == 1:
        x = np.array([1.0], dtype=np.float64)
        return float(np.max(A[:, 0])), x, 1.0

    shift = max(1.0, float(-np.min(A)) + 1.0)
    Ap = A + shift
    T = np.zeros((m + 1, n + m + 1), dtype=np.float64)
    T[:m, :n] = Ap
    T[:m, n : n + m] = np.eye(m, dtype=np.float64)
    T[:m, -1] = 1.0
    T[m, :n] = -1.0
    basis = list(range(n, n + m))

    for _ in range(10000):
        neg = np.where(T[m, :-1] < -1e-12)[0]
        if len(neg) == 0:
            break
        col = int(neg[0])
        col_vals = T[:m, col]
        pos = np.where(col_vals > 1e-12)[0]
        if len(pos) == 0:
            break
        ratios = T[pos, -1] / col_vals[pos]
        min_r = float(np.min(ratios))
        cands = pos[np.abs(ratios - min_r) <= 1e-12]
        row = int(min(cands, key=lambda r: basis[r]))
        pivot = T[row, col]
        T[row, :] /= pivot
        for r in range(m + 1):
            if r != row and abs(T[r, col]) > 1e-15:
                T[r, :] -= T[r, col] * T[row, :]
        basis[row] = col

    y = np.zeros(n, dtype=np.float64)
    for r, b in enumerate(basis):
        if b < n:
            y[b] = max(0.0, float(T[r, -1]))
    ysum = float(np.sum(y))
    if ysum <= 1e-15:
        best_j = int(np.argmin(np.max(A, axis=0)))
        x = np.zeros(n, dtype=np.float64)
        x[best_j] = 1.0
    else:
        x = np.maximum(y / ysum, 0.0)
        x /= float(np.sum(x))

    v = float(np.max(A @ x))
    s2 = float(np.sum(x * x))
    eff = (1.0 / s2) if s2 > 1e-15 else 1.0
    return v, x, eff


def wilson_ci_pct(score_sum: float, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """Exact Wilson 95% confidence interval in percentage points [0, 100]."""
    if n <= 0:
        return (0.0, 100.0)
    p = max(0.0, min(1.0, float(score_sum) / float(n)))
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (max(0.0, (center - half) * 100.0), min(100.0, (center + half) * 100.0))


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _compute_deploy_minimax_from_payoff(
    payoff_path: Path,
    exclude_labels: Sequence[str] = ("dfa_ref",),
) -> Tuple[float, float, Dict[str, float]]:
    """Compute (minimax_wr_pct, eff_support, active_weights) from a payoff JSON."""
    data = _load_json(payoff_path)
    labels = [c["meta"]["label"] for c in data["checkpoints"]]
    roles: Dict[str, str] = data.get("meta", {}).get("roles") or {}
    neural = [lbl for lbl in labels if lbl not in exclude_labels]
    if roles:
        mains = [lbl for lbl in neural if roles.get(lbl) == "main"]
    else:
        mains = [lbl for lbl in neural if not lbl.startswith("exp_")]
    if not mains:
        mains = list(neural)

    M = data["h2h"]["matrix"]
    A = np.zeros((len(neural), len(mains)), dtype=np.float64)
    for i, a in enumerate(neural):
        for j, b in enumerate(mains):
            if a == b:
                A[i, j] = 0.5
            else:
                A[i, j] = float(M[a][b]["wr_pct"]) / 100.0

    v, x, eff = solve_deploy_minimax_lp(A)
    weights = {mains[j]: float(x[j]) for j in range(len(mains)) if x[j] > 1e-4}
    return v * 100.0, eff, weights


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------

@dataclass
class MilestonePoint:
    key: str                      # e.g. "r8", "r14", "r16", "r17"
    label: str                    # e.g. "R16\n(Gen 7)"
    short_label: str              # e.g. "R16 (Gen 7)"
    sublabel: str                 # e.g. "2-Rd BF 56.2%"
    regime: str                   # "single_map" or "multi_map"
    post_main_minimax_pct: float
    post_main_eff_support: float
    end_minimax_pct: float
    end_eff_support: float
    worst_exp_wr_pct: float
    other_exp_wr_pct: Optional[float] = None
    worst_exp_name: str = ""
    post_main_bf_pct: Optional[float] = None
    post_main_bf_eff: Optional[float] = None
    end_bf_pct: Optional[float] = None
    end_bf_eff: Optional[float] = None
    pool_size: Optional[int] = None
    source_path: str = ""


@dataclass
class NormalizedModelAudit:
    label: str
    gen_key: str                  # e.g. "r11", "r16", "r17"
    tag: str                      # human label
    v4_ho_pct: float
    v4_ho_ci: Tuple[float, float]
    gauntlet_pct: float
    gauntlet_ci: Tuple[float, float]
    offside_dfaref_pct: float
    offside_dfaref_ci: Tuple[float, float]
    ood9_pct: float
    ood9_ci: Tuple[float, float]
    ood25_pct: Optional[float]
    ood25_ci: Optional[Tuple[float, float]]
    bloon_circles_pct: float
    bloon_circles_gm: Optional[float]
    bloon_circles_pf: Optional[float]
    battle_park_dfaref_pct: float
    battle_park_ood_pct: Optional[float]
    fork_c3_pct: float
    fork_c3_ci: Tuple[float, float]
    fork_rlock_pct: float
    fork_rlock_ci: Tuple[float, float]
    ood9_per_map: Dict[str, Tuple[float, float]] = field(default_factory=dict)


@dataclass
class PortfolioMatrixData:
    gen_slug: str                 # e.g. "r16"
    gen_title: str                # e.g. "R16 (Gen 7)"
    source_dir: str
    ordered_labels: List[str]
    roles: Dict[str, str]
    matrix: np.ndarray            # (n, n) float WR% (NaN on diagonal)
    post_main_exact_weights: Dict[str, float]
    post_main_exact_minimax_pct: float
    post_main_exact_eff: float
    post_main_bf_minimax_pct: Optional[float]
    post_main_bf_eff: Optional[float]
    end_weights: Dict[str, float]
    end_minimax_pct: float
    end_eff_support: float
    end_bf_minimax_pct: Optional[float]
    end_bf_eff: Optional[float]
    current_exps: List[str]
    block_splits: Tuple[int, int, int]  # (n_active_end, n_all_mains, n_mains + n_curr_exps)
    tri_nodes: List[str]          # top-3 Post-Main active defenders (or End active)
    tri_edges: List[Tuple[str, str, float]]  # directed (winner, loser, wr_pct)
    tri_is_cycle: bool
    exp_bullets: List[str]
    exp_h2h_self_vs_cross: Optional[Dict[str, Any]] = None


@dataclass
class GenSummaryCardData:
    gen_key: str                  # "r11" .. "r17"
    gen_title: str                # "R16 (Gen 7)"
    regime_tag: str               # "2-Rd Mini-PSRO"
    apex_model: str               # "r16_s1_gen"
    milestone: MilestonePoint
    audit: NormalizedModelAudit
    best_c3_fork: Tuple[str, float]       # (model_name, score)
    best_rlock_fork: Tuple[str, float]    # (model_name, score)
    best_bloon_circles: Tuple[str, float] # (model_name, score)
    n_active_end_defenders: int
    top_end_defender: Tuple[str, float]   # (name, weight_pct)
    is_latest: bool = False


# ---------------------------------------------------------------------------
# Multi-Gen Milestone Loader (R8 -> R16 + Optional R17 / R18)
# ---------------------------------------------------------------------------

def _extract_exp_wrs_from_scorecard_gen(gen_entry: Dict[str, Any]) -> List[Tuple[str, float]]:
    out: List[Tuple[str, float]] = []
    for e in gen_entry.get("exploiters", []):
        ev = e.get("mixture_eval") or {}
        wr = ev.get("mixture_wr_pct")
        if wr is None:
            wr = e.get("mixture_wr_pct")
        if wr is not None:
            out.append((str(e.get("name", "exp")), float(wr)))
    return out


def _try_load_stage_milestone(
    gen_dir: Optional[Path],
    key: str,
    label: str,
    short_label: str,
    base_sublabel: str,
) -> Optional[MilestonePoint]:
    """Load an R13-R18 stage2_summary.json + stage3_summary.json milestone cleanly."""
    if gen_dir is None or not gen_dir.exists():
        return None

    s2_path = gen_dir / "stage2_summary.json"
    s3_path = gen_dir / "stage3_summary.json"
    if s2_path.exists() and s3_path.exists():
        s2 = _load_json(s2_path)
        s3 = _load_json(s3_path)

        # Prefer exact LP Post-Main so the trajectory curve stays apples-to-apples R8 -> R18
        pm_exact = s2.get("deploy_minimax_post_main_exact") or s2.get("deploy_minimax_post_main") or {}
        pm_bf = s2.get("deploy_minimax_post_main_basin_floored")
        if pm_bf is None and s2.get("deploy_minimax_post_main_exact") and s2.get("deploy_minimax_post_main"):
            pm_bf = s2["deploy_minimax_post_main"]

        em_exact = s3.get("deploy_minimax_end_exact") or s3.get("deploy_minimax_end") or {}
        em_bf = s3.get("deploy_minimax_end_basin_floored")

        exps_dict = s3.get("exploiters") or {}
        exps: List[Tuple[str, float]] = []
        for name, info in exps_dict.items():
            wr = info.get("mixture_wr_pct")
            if wr is None and isinstance(info.get("mixture_eval"), dict):
                wr = info["mixture_eval"].get("mixture_wr_pct")
            if wr is not None:
                exps.append((name, float(wr)))

        if pm_exact and em_exact and exps:
            exps.sort(key=lambda t: t[1], reverse=True)
            pm_bf_pct = float(pm_bf["minimax_attacker_wr_pct"]) if isinstance(pm_bf, dict) and "minimax_attacker_wr_pct" in pm_bf else None
            pm_bf_eff = float(pm_bf["eff_support"]) if isinstance(pm_bf, dict) and "eff_support" in pm_bf else None
            em_bf_pct = float(em_bf["minimax_attacker_wr_pct"]) if isinstance(em_bf, dict) and "minimax_attacker_wr_pct" in em_bf else None
            em_bf_eff = float(em_bf["eff_support"]) if isinstance(em_bf, dict) and "eff_support" in em_bf else None

            sub = base_sublabel
            if pm_bf_pct is not None and abs(pm_bf_pct - float(pm_exact["minimax_attacker_wr_pct"])) > 0.05:
                sub = f"{base_sublabel}\nBF {pm_bf_pct:.1f}%"

            pool_sz = None
            end_pop = s3.get("end_population")
            if isinstance(end_pop, list):
                pool_sz = len(end_pop)
            elif isinstance(em_exact.get("weights_by_name"), dict):
                pool_sz = len(em_exact["weights_by_name"])

            return MilestonePoint(
                key=key,
                label=label,
                short_label=short_label,
                sublabel=sub,
                regime="multi_map",
                post_main_minimax_pct=float(pm_exact["minimax_attacker_wr_pct"]),
                post_main_eff_support=float(pm_exact["eff_support"]),
                end_minimax_pct=float(em_exact["minimax_attacker_wr_pct"]),
                end_eff_support=float(em_exact["eff_support"]),
                worst_exp_wr_pct=exps[0][1],
                other_exp_wr_pct=exps[1][1] if len(exps) > 1 else None,
                worst_exp_name=exps[0][0],
                post_main_bf_pct=pm_bf_pct,
                post_main_bf_eff=pm_bf_eff,
                end_bf_pct=em_bf_pct,
                end_bf_eff=em_bf_eff,
                pool_size=pool_sz,
                source_path=str(gen_dir.name),
            )

    # Fallback: scorecard.json layout
    for sc_rel in ("scorecard.json", "psro/scorecard.json"):
        sc_path = gen_dir / sc_rel
        if sc_path.exists():
            sc = _load_json(sc_path)
            gens = sc.get("generations") or []
            if not gens:
                continue
            g = gens[-1]
            pm = g.get("deploy_minimax_post_main_exact") or g.get("deploy_minimax_post_main")
            em = g.get("deploy_minimax_end_exact") or g.get("deploy_minimax_end")
            exps = _extract_exp_wrs_from_scorecard_gen(g)
            if pm and em and exps:
                exps.sort(key=lambda t: t[1], reverse=True)
                return MilestonePoint(
                    key=key,
                    label=label,
                    short_label=short_label,
                    sublabel=base_sublabel,
                    regime="multi_map",
                    post_main_minimax_pct=float(pm["minimax_attacker_wr_pct"]),
                    post_main_eff_support=float(pm["eff_support"]),
                    end_minimax_pct=float(em["minimax_attacker_wr_pct"]),
                    end_eff_support=float(em["eff_support"]),
                    worst_exp_wr_pct=exps[0][1],
                    other_exp_wr_pct=exps[1][1] if len(exps) > 1 else None,
                    worst_exp_name=exps[0][0],
                    source_path=str(gen_dir.name),
                )

    return None


def load_exploitability_trajectory(
    r8_dir: Path,
    r11_dir: Path,
    r12_dir: Path,
    r13_dir: Path,
    extra_gen_dirs: Sequence[Tuple[str, str, str, str, Optional[Path]]],
) -> List[MilestonePoint]:
    """Parse committed R8 -> R9 -> R11 -> R12 -> R13 -> R14 -> R15 -> R16 (+ R17/R18)."""
    points: List[MilestonePoint] = []

    # --- R8 (Gen 2) & R9 (Gen 4) from logs/v5_nash_psro_r8 ---
    r8_sc = _load_json(r8_dir / "scorecard.json")
    r8_gens = {int(g["generation"]): g for g in r8_sc["generations"]}
    for gen_idx, key, label, short_lbl in [
        (2, "r8", "R8\n(Gen 2)", "R8 (Gen 2)"),
        (4, "r9", "R9\n(Gen 4)", "R9 (Gen 4)"),
    ]:
        g = r8_gens[gen_idx]
        pm_wr, pm_eff, _ = _compute_deploy_minimax_from_payoff(r8_dir / f"payoff_gen{gen_idx}_post_main.json")
        em_wr, em_eff, _ = _compute_deploy_minimax_from_payoff(r8_dir / f"payoff_gen{gen_idx}_end.json")
        exps = sorted(_extract_exp_wrs_from_scorecard_gen(g), key=lambda t: t[1], reverse=True)
        points.append(
            MilestonePoint(
                key=key,
                label=label,
                short_label=short_lbl,
                sublabel="Offside-only",
                regime="single_map",
                post_main_minimax_pct=pm_wr,
                post_main_eff_support=pm_eff,
                end_minimax_pct=em_wr,
                end_eff_support=em_eff,
                worst_exp_wr_pct=exps[0][1],
                other_exp_wr_pct=exps[1][1] if len(exps) > 1 else None,
                worst_exp_name=exps[0][0],
                source_path=str(r8_dir.name),
            )
        )

    # --- R11 (Gen 2) ---
    r11_sc = _load_json(r11_dir / "scorecard.json")
    r11_g2 = [g for g in r11_sc["generations"] if int(g["generation"]) == 2][0]
    r11_pm_wr, r11_pm_eff, _ = _compute_deploy_minimax_from_payoff(r11_dir / "payoff_gen2_post_main_neural.json")
    r11_em_wr, r11_em_eff, _ = _compute_deploy_minimax_from_payoff(r11_dir / "payoff_gen2_end.json")
    r11_exps = sorted(_extract_exp_wrs_from_scorecard_gen(r11_g2), key=lambda t: t[1], reverse=True)
    points.append(
        MilestonePoint(
            key="r11",
            label="R11\n(Gen 2)",
            short_label="R11 (Gen 2)",
            sublabel="M=24 QRE",
            regime="multi_map",
            post_main_minimax_pct=r11_pm_wr,
            post_main_eff_support=r11_pm_eff,
            end_minimax_pct=r11_em_wr,
            end_eff_support=r11_em_eff,
            worst_exp_wr_pct=r11_exps[0][1],
            other_exp_wr_pct=r11_exps[1][1] if len(r11_exps) > 1 else None,
            worst_exp_name=r11_exps[0][0],
            source_path=str(r11_dir.name),
        )
    )

    # --- R12 (Gen 3) ---
    r12_sc = _load_json(r12_dir / "psro" / "scorecard.json")
    r12_g1 = r12_sc["generations"][0]
    r12_pm = r12_g1["deploy_minimax_post_main"]
    r12_em = r12_g1["deploy_minimax_end"]
    r12_exps = sorted(_extract_exp_wrs_from_scorecard_gen(r12_g1), key=lambda t: t[1], reverse=True)
    points.append(
        MilestonePoint(
            key="r12",
            label="R12\n(Gen 3)",
            short_label="R12 (Gen 3)",
            sublabel="M=30 QRE",
            regime="multi_map",
            post_main_minimax_pct=float(r12_pm["minimax_attacker_wr_pct"]),
            post_main_eff_support=float(r12_pm["eff_support"]),
            end_minimax_pct=float(r12_em["minimax_attacker_wr_pct"]),
            end_eff_support=float(r12_em["eff_support"]),
            worst_exp_wr_pct=r12_exps[0][1],
            other_exp_wr_pct=r12_exps[1][1] if len(r12_exps) > 1 else None,
            worst_exp_name=r12_exps[0][0],
            source_path=str(r12_dir.name),
        )
    )

    # --- R13 (Gen 4) ---
    r13_pt = _try_load_stage_milestone(r13_dir, "r13", "R13\n(Gen 4)", "R13 (Gen 4)", "3-Main Ortho")
    if r13_pt is not None:
        points.append(r13_pt)

    # --- R14 (Gen 5) .. R18 (Gen 9) ---
    for key, label, short_lbl, sublbl, gdir in extra_gen_dirs:
        pt = _try_load_stage_milestone(gdir, key, label, short_lbl, sublbl)
        if pt is not None:
            points.append(pt)

    return points


# ---------------------------------------------------------------------------
# Audit Adapters: Legacy (R11-R13) + v5_r14_multimap_acceptance_v1 (R14-R18)
# ---------------------------------------------------------------------------

def _infer_gen_key(model_name: str, fallback: str = "") -> str:
    m = re.match(r"^(r\d+)_", model_name.lower())
    if m:
        return m.group(1)
    return fallback or "gen"


def _normalize_legacy_audit_entry(name: str, entry: Dict[str, Any]) -> NormalizedModelAudit:
    """Normalize an entry from R13's audit/audit_summary.json."""
    ood9 = entry["ood9"]
    ood9_pct = float(ood9["combined_ood9_pct"])
    ood9_ci_raw = ood9.get("combined_ci95") or [ood9_pct, ood9_pct]
    per_map_out: Dict[str, Tuple[float, float]] = {}
    for mp in OOD9_MAPS:
        if mp in ood9["per_map"]:
            gm = float(ood9["per_map"][mp]["gm_score"])
            pf = float(ood9["per_map"][mp]["pf_score"])
            per_map_out[mp] = (gm, pf)

    bc_gm, bc_pf = per_map_out.get("bloon_circles", (0.0, 0.0))
    bc_mean = 0.5 * (bc_gm + bc_pf)

    dfa_off = entry["dfa_ref_p0"]["offside"]
    dfa_off_ci = dfa_off.get("ci95") or [dfa_off["score_pct"], dfa_off["score_pct"]]
    dfa_bp = entry["dfa_ref_p0"]["battle_park"]

    fk_c3 = entry["forks_r16_28"]["c3_t256_fork25"]
    fk_c3_ci = fk_c3.get("ci95") or [fk_c3["score_pct"], fk_c3["score_pct"]]
    fk_rl = entry["forks_r16_28"]["v5_randlock_anchor"]
    fk_rl_ci = fk_rl.get("ci95") or [fk_rl["score_pct"], fk_rl["score_pct"]]

    v4s = entry["v4_suite"]
    ho3_matches = [x for x in v4s["matches"] if "baked" not in x["v4_label"].lower()]
    tot_w = sum(float(x["v5_wins"]) + 0.5 * float(x.get("draws", 0)) for x in ho3_matches)
    tot_n = sum(int(x["completed"]) for x in ho3_matches)
    v4_ci = wilson_ci_pct(tot_w, tot_n)

    g10 = entry["gauntlet_10bot"]
    g10_ci = g10.get("ci95") or [g10["macro_wr_pct"], g10["macro_wr_pct"]]

    return NormalizedModelAudit(
        label=name,
        gen_key=_infer_gen_key(name),
        tag=MODEL_SHORT_TAGS.get(name, name),
        v4_ho_pct=float(v4s["ho3_mean_pct"]),
        v4_ho_ci=(float(v4_ci[0]), float(v4_ci[1])),
        gauntlet_pct=float(g10["macro_wr_pct"]),
        gauntlet_ci=(float(g10_ci[0]), float(g10_ci[1])),
        offside_dfaref_pct=float(dfa_off["score_pct"]),
        offside_dfaref_ci=(float(dfa_off_ci[0]), float(dfa_off_ci[1])),
        ood9_pct=ood9_pct,
        ood9_ci=(float(ood9_ci_raw[0]), float(ood9_ci_raw[1])),
        ood25_pct=None,
        ood25_ci=None,
        bloon_circles_pct=bc_mean,
        bloon_circles_gm=bc_gm,
        bloon_circles_pf=bc_pf,
        battle_park_dfaref_pct=float(dfa_bp["score_pct"]),
        battle_park_ood_pct=None,
        fork_c3_pct=float(fk_c3["score_pct"]),
        fork_c3_ci=(float(fk_c3_ci[0]), float(fk_c3_ci[1])),
        fork_rlock_pct=float(fk_rl["score_pct"]),
        fork_rlock_ci=(float(fk_rl_ci[0]), float(fk_rl_ci[1])),
        ood9_per_map=per_map_out,
    )


def _normalize_v5_r14_subject(s0: Dict[str, Any], gen_key_fallback: str = "") -> NormalizedModelAudit:
    """Normalize a single subject from v5_r14_multimap_acceptance_v1 JSON."""
    label = str(s0["meta"]["label"])
    ood_splits = s0.get("ood_splits_summary") or {}
    suites = s0.get("suites") or {}

    # OOD9
    ood9_sum = ood_splits.get("OOD9") or {}
    ood9_pct = float(ood9_sum["wr_pct"])
    ood9_ci_raw = ood9_sum.get("wilson_ci95_pct") or ood9_sum.get("boot_ci95_pct") or [ood9_pct, ood9_pct]
    per_map_out: Dict[str, Tuple[float, float]] = {}
    ood9_pm = (suites.get("ood9") or {}).get("per_map") or {}
    for mp in OOD9_MAPS:
        if mp in ood9_pm:
            gm = float(ood9_pm[mp]["gm"]["wr_pct"])
            pf = float(ood9_pm[mp]["pf"]["wr_pct"])
            per_map_out[mp] = (gm, pf)

    # OOD25 (optional, present in R14+)
    ood25_sum = ood_splits.get("OOD25")
    ood25_pct = float(ood25_sum["wr_pct"]) if isinstance(ood25_sum, dict) and "wr_pct" in ood25_sum else None
    ood25_ci: Optional[Tuple[float, float]] = None
    if isinstance(ood25_sum, dict) and ood25_pct is not None:
        raw_c25 = ood25_sum.get("wilson_ci95_pct") or ood25_sum.get("boot_ci95_pct") or [ood25_pct, ood25_pct]
        ood25_ci = (float(raw_c25[0]), float(raw_c25[1]))

    # bloon_circles
    if "bloon_circles" in per_map_out:
        bc_gm, bc_pf = per_map_out["bloon_circles"]
        bc_mean = 0.5 * (bc_gm + bc_pf)
    elif isinstance(ood_splits.get("bloon_circles"), dict):
        bc_mean = float(ood_splits["bloon_circles"]["wr_pct"])
        bc_gm, bc_pf = None, None
    else:
        bc_mean, bc_gm, bc_pf = 0.0, None, None

    # battle_park OOD (GM+PF) & DfaRef
    bp_ood_sum = ood_splits.get("battle_park")
    bp_ood_pct = float(bp_ood_sum["wr_pct"]) if isinstance(bp_ood_sum, dict) and "wr_pct" in bp_ood_sum else None

    dfa_pm = (suites.get("dfa_ref") or {}).get("per_map") or {}
    dfa_off = dfa_pm["offside"]
    dfa_off_ci = dfa_off.get("wilson_ci95_pct") or dfa_off.get("boot_ci95_pct") or [dfa_off["wr_pct"], dfa_off["wr_pct"]]
    dfa_bp = dfa_pm["battle_park"]

    # Held-out R16-R28 mirror-balanced forks
    forks_opps = (suites.get("forks") or {}).get("opponents") or {}
    fk_c3 = forks_opps["c3_t256_fork25"]
    fk_c3_ci = fk_c3.get("paired_ci95_pct") or fk_c3.get("wilson_ci95_pct") or [fk_c3["score_pct"], fk_c3["score_pct"]]
    fk_rl = forks_opps["v5_randlock_anchor"]
    fk_rl_ci = fk_rl.get("paired_ci95_pct") or fk_rl.get("wilson_ci95_pct") or [fk_rl["score_pct"], fk_rl["score_pct"]]

    # 3-HO V4 (matches is a dict in v5_r14_multimap_acceptance_v1!)
    v4s = suites["v4_heldout"]
    v4_matches = v4s.get("matches")
    tot_w, tot_n = 0.0, 0
    if isinstance(v4_matches, dict):
        for k, x in v4_matches.items():
            if not x.get("is_canary", False) and "baked" not in k.lower():
                tot_w += float(x["wins"]) + 0.5 * float(x.get("draws", 0))
                tot_n += int(x["games"])
    elif isinstance(v4_matches, list):
        for x in v4_matches:
            lbl_k = str(x.get("v4_label", x.get("opponent", "")))
            if not x.get("is_canary", False) and "baked" not in lbl_k.lower():
                tot_w += float(x.get("wins", x.get("v5_wins", 0))) + 0.5 * float(x.get("draws", 0))
                tot_n += int(x.get("games", x.get("completed", 0)))
    v4_pct = float(v4s["ho3_mean_score_pct"])
    v4_ci = wilson_ci_pct(tot_w, tot_n) if tot_n > 0 else (v4_pct, v4_pct)

    # 10-Bot Gauntlet
    g10 = suites["gauntlet"]
    g10_pct = float(g10["macro_wr_pct"])
    g10_ci = g10.get("wilson_ci95_pct") or g10.get("boot_ci95_pct") or [g10_pct, g10_pct]

    gkey = _infer_gen_key(label, fallback=gen_key_fallback)
    default_tag = f"{gkey.upper()} Main"
    return NormalizedModelAudit(
        label=label,
        gen_key=gkey,
        tag=MODEL_SHORT_TAGS.get(label, default_tag),
        v4_ho_pct=v4_pct,
        v4_ho_ci=(float(v4_ci[0]), float(v4_ci[1])),
        gauntlet_pct=g10_pct,
        gauntlet_ci=(float(g10_ci[0]), float(g10_ci[1])),
        offside_dfaref_pct=float(dfa_off["wr_pct"]),
        offside_dfaref_ci=(float(dfa_off_ci[0]), float(dfa_off_ci[1])),
        ood9_pct=ood9_pct,
        ood9_ci=(float(ood9_ci_raw[0]), float(ood9_ci_raw[1])),
        ood25_pct=ood25_pct,
        ood25_ci=ood25_ci,
        bloon_circles_pct=bc_mean,
        bloon_circles_gm=bc_gm,
        bloon_circles_pf=bc_pf,
        battle_park_dfaref_pct=float(dfa_bp["wr_pct"]),
        battle_park_ood_pct=bp_ood_pct,
        fork_c3_pct=float(fk_c3["score_pct"]),
        fork_c3_ci=(float(fk_c3_ci[0]), float(fk_c3_ci[1])),
        fork_rlock_pct=float(fk_rl["score_pct"]),
        fork_rlock_ci=(float(fk_rl_ci[0]), float(fk_rl_ci[1])),
        ood9_per_map=per_map_out,
    )


def load_v5_r14_audit_dir(gen_dir: Path, gen_key: str) -> Dict[str, NormalizedModelAudit]:
    """Scan gen_dir/audit/audit_*.json (v5_r14_multimap_acceptance_v1) for main models."""
    audit_dir = gen_dir / "audit"
    if not audit_dir.exists():
        return {}
    out: Dict[str, NormalizedModelAudit] = {}
    for p in sorted(audit_dir.glob("audit_*.json")):
        fname = p.name.lower()
        if any(skip in fname for skip in ("_rebaseline", "_deploy_minimax", "_exp_")):
            continue
        try:
            doc = _load_json(p)
        except Exception:
            continue
        if doc.get("schema") != "v5_r14_multimap_acceptance_v1":
            continue
        subjects = doc.get("subjects") or []
        if not subjects:
            continue
        s0 = subjects[0]
        if s0.get("meta", {}).get("is_ensemble", False):
            continue
        norm = _normalize_v5_r14_subject(s0, gen_key_fallback=gen_key)
        out[norm.label] = norm
    return out


def collect_all_model_audits(
    r13_dir: Path,
    extra_gen_dirs: Sequence[Tuple[str, Path]],
) -> Tuple[Dict[str, NormalizedModelAudit], Dict[str, List[NormalizedModelAudit]]]:
    """Collect normalized audits across R11-R13 (legacy) and R14-R18 (v5_r14 schema)."""
    by_model: Dict[str, NormalizedModelAudit] = {}
    by_gen: Dict[str, List[NormalizedModelAudit]] = {}

    # Legacy R13 audit summary covers R11, R12, R13
    r13_audit_path = r13_dir / "audit" / "audit_summary.json"
    if r13_audit_path.exists():
        raw_models = _load_json(r13_audit_path).get("models") or {}
        for mname, entry in raw_models.items():
            if mname.startswith("exp_"):
                continue
            norm = _normalize_legacy_audit_entry(mname, entry)
            by_model[mname] = norm
            by_gen.setdefault(norm.gen_key, []).append(norm)

    # R14+ per-model v5_r14_multimap_acceptance_v1 audits
    for gkey, gdir in extra_gen_dirs:
        if gdir is None or not gdir.exists():
            continue
        found = load_v5_r14_audit_dir(gdir, gen_key=gkey)
        for mname, norm in found.items():
            by_model[mname] = norm
            by_gen.setdefault(gkey, []).append(norm)

    return by_model, by_gen


def select_curated_apex_roster(
    by_model: Dict[str, NormalizedModelAudit],
    by_gen: Dict[str, List[NormalizedModelAudit]],
    custom_models: Optional[Sequence[str]] = None,
) -> List[NormalizedModelAudit]:
    """Return curated apex-per-gen comparison roster (r11_g1_s2 .. r16_s1_gen + r17/r18)."""
    if custom_models:
        return [by_model[m] for m in custom_models if m in by_model]

    preferred_apex = [
        ("r11", "r11_g1_s2"),
        ("r12", "r12_s2"),
        ("r13", "r13_s1_gen"),
        ("r14", "r14_s1_gen"),
        ("r15", "r15_s1_gen"),
        ("r16", "r16_s1_gen"),
        ("r17", "r17_s1_gen"),
        ("r18", "r18_s1_gen"),
    ]
    roster: List[NormalizedModelAudit] = []
    seen = set()
    for gkey, default_name in preferred_apex:
        if default_name in by_model:
            roster.append(by_model[default_name])
            seen.add(default_name)
        elif gkey in by_gen and by_gen[gkey]:
            # Fallback to highest OOD25/OOD9 generalist in that gen
            best = max(
                by_gen[gkey],
                key=lambda a: (a.ood25_pct if a.ood25_pct is not None else a.ood9_pct, a.ood9_pct),
            )
            if best.label not in seen:
                roster.append(best)
                seen.add(best.label)
    return roster


# ---------------------------------------------------------------------------
# Parameterized Portfolio Matrix Loader (Works for R13..R18)
# ---------------------------------------------------------------------------

def _infer_gen_meta_from_dir(gen_dir: Path) -> Tuple[str, str]:
    name = gen_dir.name.lower()
    m = re.search(r"r(\d+)", name)
    rnum = int(m.group(1)) if m else 16
    gen_map = {13: 4, 14: 5, 15: 6, 16: 7, 17: 8, 18: 9}
    gnum = gen_map.get(rnum, max(1, rnum - 9))
    return f"r{rnum}", f"R{rnum} (Gen {gnum})"


def load_portfolio_matrix_data(gen_dir: Path, gen_slug: Optional[str] = None, gen_title: Optional[str] = None) -> PortfolioMatrixData:
    """Load parameterized latest-gen H2H payoff matrix, active support, and exploiter bullets."""
    inferred_slug, inferred_title = _infer_gen_meta_from_dir(gen_dir)
    gslug = gen_slug or inferred_slug
    gtitle = gen_title or inferred_title

    pm_json = _load_json(gen_dir / "payoff_post_main_deploy_minimax.json")
    end_json = _load_json(gen_dir / "payoff_end_deploy_minimax.json")
    s2 = _load_json(gen_dir / "stage2_summary.json")
    s3 = _load_json(gen_dir / "stage3_summary.json")

    raw_labels = [c["meta"]["label"] for c in end_json["checkpoints"]]
    roles: Dict[str, str] = end_json.get("meta", {}).get("roles") or {}
    M_dict = end_json["h2h"]["matrix"]

    # Exact LP weights (Post-Main & End)
    pm_exact = s2.get("deploy_minimax_post_main_exact") or s2.get("deploy_minimax_post_main") or {}
    pm_bf = s2.get("deploy_minimax_post_main_basin_floored")
    if pm_bf is None and s2.get("deploy_minimax_post_main_exact") and s2.get("deploy_minimax_post_main"):
        pm_bf = s2["deploy_minimax_post_main"]

    em_exact = s3.get("deploy_minimax_end_exact") or s3.get("deploy_minimax_end") or {}
    em_bf = s3.get("deploy_minimax_end_basin_floored")

    pm_w_raw = pm_exact.get("weights_by_name") or pm_json.get("h2h", {}).get("nash", {}).get("weights") or {}
    em_w_raw = em_exact.get("weights_by_name") or end_json.get("h2h", {}).get("nash", {}).get("weights") or {}
    pm_weights = {k: float(v) for k, v in pm_w_raw.items() if float(v) > 1e-4}
    end_weights = {k: float(v) for k, v in em_w_raw.items() if float(v) > 1e-4}

    curr_exps = [k for k in (s3.get("exploiters") or {}).keys() if k in raw_labels]

    def _is_main(lbl: str) -> bool:
        if roles:
            return roles.get(lbl) == "main"
        return not lbl.startswith("exp_")

    all_mains = [lbl for lbl in raw_labels if _is_main(lbl)]
    all_exps = [lbl for lbl in raw_labels if not _is_main(lbl)]

    active_end_mains = sorted(
        [lbl for lbl in all_mains if end_weights.get(lbl, 0.0) > 1e-4],
        key=lambda l: (-end_weights.get(l, 0.0), -pm_weights.get(l, 0.0), l),
    )
    other_mains = sorted(
        [lbl for lbl in all_mains if lbl not in active_end_mains],
        key=lambda l: (-pm_weights.get(l, 0.0), 0 if l.startswith(f"{gslug}_") else 1, l),
    )
    prior_exps = [lbl for lbl in all_exps if lbl not in curr_exps]
    # Put current-gen mini-exploiters (e.g. exp_r16a_*) right after curr_exps
    prior_exps.sort(key=lambda l: (0 if gslug in l else 1, l))

    ordered = active_end_mains + other_mains + curr_exps + prior_exps
    n = len(ordered)
    mat = np.full((n, n), np.nan, dtype=np.float64)
    for i, a in enumerate(ordered):
        for j, b in enumerate(ordered):
            if i != j:
                mat[i, j] = float(M_dict[a][b]["wr_pct"])

    n_active_end = len(active_end_mains)
    n_all_mains = len(active_end_mains) + len(other_mains)
    n_end_curr_exps = n_all_mains + len(curr_exps)

    # Top-3 Post-Main Exact LP support triangle (fallback to End support if <3 active)
    pm_sorted = sorted(pm_weights.items(), key=lambda t: -t[1])
    if len(pm_sorted) >= 3:
        tri_nodes = [k for k, _ in pm_sorted[:3]]
    else:
        end_sorted = sorted(end_weights.items(), key=lambda t: -t[1])
        tri_nodes = [k for k, _ in end_sorted[:3]]
        for lbl in ordered:
            if len(tri_nodes) >= 3:
                break
            if lbl not in tri_nodes and _is_main(lbl):
                tri_nodes.append(lbl)

    # Orient each edge from winner (>=50%) to loser
    tri_edges: List[Tuple[str, str, float]] = []
    out_deg: Dict[str, int] = {u: 0 for u in tri_nodes}
    for i in range(len(tri_nodes)):
        for j in range(i + 1, len(tri_nodes)):
            u, v = tri_nodes[i], tri_nodes[j]
            wr_uv = float(M_dict[u][v]["wr_pct"])
            wr_vu = float(M_dict[v][u]["wr_pct"])
            if wr_uv >= wr_vu:
                tri_edges.append((u, v, wr_uv))
                out_deg[u] += 1
            else:
                tri_edges.append((v, u, wr_vu))
                out_deg[v] += 1
    tri_is_cycle = len(tri_nodes) == 3 and all(out_deg[u] == 1 for u in tri_nodes)

    # Dynamic 3 bullets for Stage-3 Dual-Basin Exploiters
    bullets: List[str] = []
    exp_h2h = s3.get("exp_h2h_self_vs_cross")
    if isinstance(exp_h2h, dict) and len(curr_exps) >= 2:
        e0, e1 = curr_exps[0], curr_exps[1]
        wr01 = float(exp_h2h.get("wr_pct", M_dict[e0][e1]["wr_pct"]))
        wdl = exp_h2h.get("wdl", "")
        if wr01 >= 50.0:
            bullets.append(f"Direct Exploiter H2H: {e0} beats {e1} {wr01:.1f}% ({wdl}) — distinct exploit basins.")
        else:
            bullets.append(f"Direct Exploiter H2H: {e1} beats {e0} {100.0 - wr01:.1f}% ({e0} {wr01:.1f}%, {wdl}) — distinct trajectories.")

    for ename in curr_exps[:2]:
        einfo = (s3.get("exploiters") or {}).get(ename, {})
        mix_wr = float(einfo.get("mixture_wr_pct", 0.0))
        # Find best main defender in pool against this exploiter (lowest attacker WR)
        def_scores = sorted(
            ((d, float(M_dict[ename][d]["wr_pct"])) for d in all_mains if d in M_dict.get(ename, {})),
            key=lambda t: t[1],
        )
        if def_scores:
            best_d, best_awr = def_scores[0]
            if len(def_scores) > 1:
                sec_d, sec_awr = def_scores[1]
                bullets.append(
                    f"{ename} ({mix_wr:.1f}% vs mix): held to {best_awr:.1f}% by {best_d} & {sec_awr:.1f}% by {sec_d}."
                )
            else:
                bullets.append(f"{ename} ({mix_wr:.1f}% vs mix): held to {best_awr:.1f}% by {best_d}.")

    return PortfolioMatrixData(
        gen_slug=gslug,
        gen_title=gtitle,
        source_dir=str(gen_dir.name),
        ordered_labels=ordered,
        roles=roles,
        matrix=mat,
        post_main_exact_weights=pm_weights,
        post_main_exact_minimax_pct=float(pm_exact["minimax_attacker_wr_pct"]),
        post_main_exact_eff=float(pm_exact["eff_support"]),
        post_main_bf_minimax_pct=float(pm_bf["minimax_attacker_wr_pct"]) if isinstance(pm_bf, dict) and "minimax_attacker_wr_pct" in pm_bf else None,
        post_main_bf_eff=float(pm_bf["eff_support"]) if isinstance(pm_bf, dict) and "eff_support" in pm_bf else None,
        end_weights=end_weights,
        end_minimax_pct=float(em_exact["minimax_attacker_wr_pct"]),
        end_eff_support=float(em_exact["eff_support"]),
        end_bf_minimax_pct=float(em_bf["minimax_attacker_wr_pct"]) if isinstance(em_bf, dict) and "minimax_attacker_wr_pct" in em_bf else None,
        end_bf_eff=float(em_bf["eff_support"]) if isinstance(em_bf, dict) and "eff_support" in em_bf else None,
        current_exps=curr_exps,
        block_splits=(n_active_end, n_all_mains, n_end_curr_exps),
        tri_nodes=tri_nodes,
        tri_edges=tri_edges,
        tri_is_cycle=tri_is_cycle,
        exp_bullets=bullets,
        exp_h2h_self_vs_cross=exp_h2h if isinstance(exp_h2h, dict) else None,
    )


# ---------------------------------------------------------------------------
# Generation Summary Cards Loader
# ---------------------------------------------------------------------------

def build_generation_summary_cards(
    milestones: Sequence[MilestonePoint],
    roster: Sequence[NormalizedModelAudit],
    by_gen: Dict[str, List[NormalizedModelAudit]],
    gen_dirs_by_key: Dict[str, Path],
) -> List[GenSummaryCardData]:
    """Assemble multi-generation scorecard data from R11 through latest completed gen."""
    ms_by_key = {m.key: m for m in milestones}
    regime_tags = {
        "r11": "M=24 QRE-PSRO",
        "r12": "M=30 QRE-PSRO",
        "r13": "3-Main Orthogonal",
        "r14": "4-Main OOD25",
        "r15": "Basin-Floored LP",
        "r16": "2-Rd Mini-PSRO",
        "r17": "Gen-8 Jugg+Long",
        "r18": "Gen-9 Multi-Fork",
    }

    cards: List[GenSummaryCardData] = []
    for idx, aud in enumerate(roster):
        gkey = aud.gen_key
        ms = ms_by_key.get(gkey)
        if ms is None:
            continue
        gen_models = by_gen.get(gkey) or [aud]
        best_c3 = max(((a.label, a.fork_c3_pct) for a in gen_models), key=lambda t: t[1])
        best_rl = max(((a.label, a.fork_rlock_pct) for a in gen_models), key=lambda t: t[1])
        best_bc = max(((a.label, a.bloon_circles_pct) for a in gen_models), key=lambda t: t[1])

        # Active End defenders count & top weight (when stage3_summary or payoff exists)
        n_act = 0
        top_def = (aud.label, 100.0)
        gdir = gen_dirs_by_key.get(gkey)
        if gdir is not None and (gdir / "stage3_summary.json").exists():
            s3 = _load_json(gdir / "stage3_summary.json")
            ew = (s3.get("deploy_minimax_end") or {}).get("weights_by_name") or {}
            act = sorted(((k, float(v) * 100.0) for k, v in ew.items() if float(v) > 1e-4), key=lambda t: -t[1])
            if act:
                n_act = len(act)
                top_def = act[0]
        elif gdir is not None and (gdir / "psro" / "scorecard.json").exists():
            sc = _load_json(gdir / "psro" / "scorecard.json")
            ew = (sc["generations"][0].get("deploy_minimax_end") or {}).get("weights_by_name") or {}
            act = sorted(((k, float(v) * 100.0) for k, v in ew.items() if float(v) > 1e-4), key=lambda t: -t[1])
            if act:
                n_act = len(act)
                top_def = act[0]
        elif gdir is not None and (gdir / "payoff_gen2_end.json").exists():
            _, _, ew = _compute_deploy_minimax_from_payoff(gdir / "payoff_gen2_end.json")
            act = sorted(((k, float(v) * 100.0) for k, v in ew.items() if float(v) > 1e-4), key=lambda t: -t[1])
            if act:
                n_act = len(act)
                top_def = act[0]

        cards.append(
            GenSummaryCardData(
                gen_key=gkey,
                gen_title=ms.short_label,
                regime_tag=regime_tags.get(gkey, ms.sublabel.replace("\n", " ")),
                apex_model=aud.label,
                milestone=ms,
                audit=aud,
                best_c3_fork=best_c3,
                best_rlock_fork=best_rl,
                best_bloon_circles=best_bc,
                n_active_end_defenders=n_act,
                top_end_defender=top_def,
                is_latest=(idx == len(roster) - 1),
            )
        )
    return cards


# ---------------------------------------------------------------------------
# Supersampled Anti-Aliased Pillow Drawing Engine
# ---------------------------------------------------------------------------

class FontBook:
    """Resolve crisp TrueType fonts on Windows/Linux with graceful fallback."""

    def __init__(self, scale: int = 2) -> None:
        self.scale = max(1, int(scale))
        self._cache: Dict[Tuple[str, int], ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}
        self._paths: Dict[str, Optional[str]] = {
            "regular": self._find_font([
                r"C:\Windows\Fonts\segoeui.ttf",
                r"C:\Windows\Fonts\arial.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            ]),
            "semibold": self._find_font([
                r"C:\Windows\Fonts\seguisb.ttf",
                r"C:\Windows\Fonts\segoeuib.ttf",
                r"C:\Windows\Fonts\arialbd.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            ]),
            "bold": self._find_font([
                r"C:\Windows\Fonts\segoeuib.ttf",
                r"C:\Windows\Fonts\arialbd.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            ]),
            "mono": self._find_font([
                r"C:\Windows\Fonts\consola.ttf",
                r"C:\Windows\Fonts\cour.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
            ]),
            "mono_bold": self._find_font([
                r"C:\Windows\Fonts\consolab.ttf",
                r"C:\Windows\Fonts\consola.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
            ]),
        }

    @staticmethod
    def _find_font(candidates: Sequence[str]) -> Optional[str]:
        for c in candidates:
            if os.path.exists(c):
                return c
        return None

    def get(self, style: str, size_pt: float) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
        px = max(8, int(round(size_pt * self.scale)))
        key = (style, px)
        if key not in self._cache:
            path = self._paths.get(style) or self._paths.get("regular")
            if path:
                self._cache[key] = ImageFont.truetype(path, px)
            else:
                self._cache[key] = ImageFont.load_default()
        return self._cache[key]


class Canvas2D:
    """High-DPI supersampled 2D vector-like canvas built on PIL."""

    def __init__(self, width: int, height: int, scale: int = 2, bg: Tuple[int, int, int] = BG_OUTER) -> None:
        self.width = int(width)
        self.height = int(height)
        self.scale = max(1, int(scale))
        self.img = Image.new("RGBA", (self.width * self.scale, self.height * self.scale), bg + (255,))
        self.draw = ImageDraw.Draw(self.img, "RGBA")
        self.fonts = FontBook(self.scale)

    def _s(self, v: float) -> float:
        return v * self.scale

    def rect(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        fill: Optional[Tuple[int, ...]] = None,
        outline: Optional[Tuple[int, ...]] = None,
        width: float = 1.0,
    ) -> None:
        self.draw.rectangle(
            [self._s(x0), self._s(y0), self._s(x1), self._s(y1)],
            fill=fill,
            outline=outline,
            width=max(1, int(round(width * self.scale))) if outline is not None else 0,
        )

    def rounded_rect(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        radius: float = 6.0,
        fill: Optional[Tuple[int, ...]] = None,
        outline: Optional[Tuple[int, ...]] = None,
        width: float = 1.0,
    ) -> None:
        self.draw.rounded_rectangle(
            [self._s(x0), self._s(y0), self._s(x1), self._s(y1)],
            radius=self._s(radius),
            fill=fill,
            outline=outline,
            width=max(1, int(round(width * self.scale))) if outline is not None else 0,
        )

    def line(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        color: Tuple[int, ...],
        width: float = 1.5,
    ) -> None:
        self.draw.line(
            [self._s(x0), self._s(y0), self._s(x1), self._s(y1)],
            fill=color,
            width=max(1, int(round(width * self.scale))),
        )

    def dashed_line(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        color: Tuple[int, ...],
        width: float = 1.5,
        dash: float = 7.0,
        gap: float = 5.0,
    ) -> None:
        dx, dy = x1 - x0, y1 - y0
        dist = math.hypot(dx, dy)
        if dist < 1e-6:
            return
        ux, uy = dx / dist, dy / dist
        pos = 0.0
        while pos < dist:
            end = min(dist, pos + dash)
            self.line(x0 + ux * pos, y0 + uy * pos, x0 + ux * end, y0 + uy * end, color, width)
            pos += dash + gap

    def polyline(
        self,
        pts: Sequence[Tuple[float, float]],
        color: Tuple[int, ...],
        width: float = 2.5,
    ) -> None:
        if len(pts) < 2:
            return
        spts = [(self._s(x), self._s(y)) for x, y in pts]
        w = max(1, int(round(width * self.scale)))
        self.draw.line(spts, fill=color, width=w, joint="curve")
        r = 0.48 * width
        for x, y in pts:
            self.draw.ellipse(
                [self._s(x - r), self._s(y - r), self._s(x + r), self._s(y + r)],
                fill=color,
            )

    def marker(
        self,
        x: float,
        y: float,
        shape: str,
        radius: float,
        fill: Tuple[int, ...],
        outline: Tuple[int, ...] = BG_OUTER,
        outline_width: float = 2.0,
    ) -> None:
        ow = max(1, int(round(outline_width * self.scale)))
        if shape == "circle":
            self.draw.ellipse(
                [self._s(x - radius), self._s(y - radius), self._s(x + radius), self._s(y + radius)],
                fill=fill,
                outline=outline,
                width=ow,
            )
        elif shape == "square":
            r = radius * 0.90
            self.draw.rectangle(
                [self._s(x - r), self._s(y - r), self._s(x + r), self._s(y + r)],
                fill=fill,
                outline=outline,
                width=ow,
            )
        elif shape == "diamond":
            r = radius * 1.18
            poly = [
                (self._s(x), self._s(y - r)),
                (self._s(x + r), self._s(y)),
                (self._s(x), self._s(y + r)),
                (self._s(x - r), self._s(y)),
            ]
            self.draw.polygon(poly, fill=fill, outline=outline)
            for k in range(4):
                p0, p1 = poly[k], poly[(k + 1) % 4]
                self.draw.line([p0, p1], fill=outline, width=ow)
        elif shape == "hollow_circle":
            self.draw.ellipse(
                [self._s(x - radius), self._s(y - radius), self._s(x + radius), self._s(y + radius)],
                fill=BG_PANEL,
                outline=fill,
                width=max(2, int(round(2.2 * self.scale))),
            )

    def arrow(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        color: Tuple[int, ...],
        width: float = 2.6,
        head_len: float = 11.0,
        head_half_w: float = 5.5,
    ) -> None:
        dx, dy = x1 - x0, y1 - y0
        dist = math.hypot(dx, dy)
        if dist < 1e-6:
            return
        ux, uy = dx / dist, dy / dist
        px, py = -uy, ux
        shaft_end_x = x1 - ux * (head_len * 0.85)
        shaft_end_y = y1 - uy * (head_len * 0.85)
        self.line(x0, y0, shaft_end_x, shaft_end_y, color, width)
        base_x = x1 - ux * head_len
        base_y = y1 - uy * head_len
        tri = [
            (self._s(x1), self._s(y1)),
            (self._s(base_x + px * head_half_w), self._s(base_y + py * head_half_w)),
            (self._s(base_x - px * head_half_w), self._s(base_y - py * head_half_w)),
        ]
        self.draw.polygon(tri, fill=color)

    def text_size(self, s: str, style: str = "regular", size: float = 12.0, line_spacing: float = 3.0) -> Tuple[float, float]:
        font = self.fonts.get(style, size)
        bbox = self.draw.multiline_textbbox((0, 0), s, font=font, spacing=int(round(line_spacing * self.scale)))
        return (bbox[2] - bbox[0]) / self.scale, (bbox[3] - bbox[1]) / self.scale

    def text(
        self,
        x: float,
        y: float,
        s: str,
        style: str = "regular",
        size: float = 12.0,
        color: Tuple[int, ...] = TEXT_PRIMARY,
        ha: str = "left",
        va: str = "top",
        align: Optional[str] = None,
        line_spacing: float = 3.0,
    ) -> None:
        font = self.fonts.get(style, size)
        sp = int(round(line_spacing * self.scale))
        al = align or ("center" if ha == "center" else ("right" if ha == "right" else "left"))
        bbox = self.draw.multiline_textbbox((0, 0), s, font=font, spacing=sp, align=al)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        sx, sy = self._s(x), self._s(y)
        if ha == "center":
            sx -= tw / 2.0
        elif ha == "right":
            sx -= tw
        if va == "center":
            sy -= th / 2.0
        elif va == "bottom":
            sy -= th
        self.draw.multiline_text(
            (sx - bbox[0], sy - bbox[1]),
            s,
            font=font,
            fill=color,
            spacing=sp,
            align=al,
        )

    def backed_text(
        self,
        x: float,
        y: float,
        s: str,
        style: str = "bold",
        size: float = 11.0,
        color: Tuple[int, ...] = TEXT_PRIMARY,
        bg: Tuple[int, ...] = (17, 24, 39, 225),
        ha: str = "center",
        va: str = "center",
        pad_x: float = 4.0,
        pad_y: float = 2.0,
    ) -> None:
        tw, th = self.text_size(s, style=style, size=size)
        x0 = x if ha == "left" else (x - tw / 2.0 if ha == "center" else x - tw)
        y0 = y if va == "top" else (y - th / 2.0 if va == "center" else y - th)
        self.rounded_rect(x0 - pad_x, y0 - pad_y, x0 + tw + pad_x, y0 + th + pad_y, radius=3.5, fill=bg)
        self.text(x, y, s, style=style, size=size, color=color, ha=ha, va=va)

    def rotated_text(
        self,
        x: float,
        y: float,
        s: str,
        angle: float,
        style: str = "regular",
        size: float = 12.0,
        color: Tuple[int, ...] = TEXT_PRIMARY,
        anchor: str = "center",
    ) -> None:
        font = self.fonts.get(style, size)
        bbox = self.draw.textbbox((0, 0), s, font=font)
        pad = 6 * self.scale
        tw = max(1, (bbox[2] - bbox[0]) + 2 * pad)
        th = max(1, (bbox[3] - bbox[1]) + 2 * pad)
        patch = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
        pdraw = ImageDraw.Draw(patch)
        pdraw.text((pad - bbox[0], pad - bbox[1]), s, font=font, fill=color)
        rot = patch.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True)
        rw, rh = rot.size
        sx, sy = int(round(self._s(x))), int(round(self._s(y)))
        if anchor == "center":
            px, py = sx - rw // 2, sy - rh // 2
        elif anchor == "bottom_left":
            px, py = sx, sy - rh
        elif anchor == "bottom_center":
            px, py = sx - rw // 2, sy - rh
        else:
            px, py = sx - rw // 2, sy - rh // 2
        self.img.alpha_composite(rot, (px, py))

    def pill(
        self,
        x: float,
        y: float,
        label: str,
        bg: Tuple[int, ...],
        fg: Tuple[int, ...],
        border: Optional[Tuple[int, ...]] = None,
        style: str = "semibold",
        size: float = 10.5,
        pad_x: float = 8.0,
        pad_y: float = 3.5,
        ha: str = "left",
        va: str = "center",
    ) -> Tuple[float, float, float, float]:
        tw, th = self.text_size(label, style=style, size=size)
        w, h = tw + 2 * pad_x, th + 2 * pad_y
        x0 = x if ha == "left" else (x - w / 2.0 if ha == "center" else x - w)
        y0 = y if va == "top" else (y - h / 2.0 if va == "center" else y - h)
        self.rounded_rect(x0, y0, x0 + w, y0 + h, radius=min(h / 2.0, 6.0), fill=bg, outline=border, width=1.2)
        self.text(x0 + w / 2.0, y0 + h / 2.0, label, style=style, size=size, color=fg, ha="center", va="center")
        return (x0, y0, x0 + w, y0 + h)

    def colorbar_horizontal(
        self,
        x0: float,
        y0: float,
        width: float,
        height: float,
        cmap_fn,
        ticks: Sequence[float] = (0.0, 25.0, 50.0, 75.0, 100.0),
        title: str = "",
    ) -> None:
        steps = max(40, int(round(width)))
        for k in range(steps):
            frac = k / max(1, steps - 1)
            val = ticks[0] + frac * (ticks[-1] - ticks[0])
            col = cmap_fn(val)
            bx0 = x0 + frac * width
            bx1 = x0 + (k + 1) / steps * width + 0.5
            self.rect(bx0, y0, bx1, y0 + height, fill=col)
        self.rect(x0, y0, x0 + width, y0 + height, outline=BORDER_STRONG, width=1.0)
        for tv in ticks:
            frac = (tv - ticks[0]) / max(1e-9, ticks[-1] - ticks[0])
            tx = x0 + frac * width
            self.line(tx, y0 + height, tx, y0 + height + 4, BORDER_STRONG, 1.0)
            self.text(tx, y0 + height + 6, f"{tv:.0f}%", style="regular", size=10.0, color=TEXT_SECONDARY, ha="center", va="top")
        if title:
            self.text(x0, y0 - 6, title, style="semibold", size=10.5, color=TEXT_SECONDARY, ha="left", va="bottom")

    def save(self, out_path: Path) -> Tuple[int, int]:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        rgb = self.img.convert("RGB")
        if self.scale > 1:
            rgb = rgb.resize((self.width, self.height), Image.Resampling.LANCZOS)
        rgb.save(out_path, format="PNG", optimize=True)
        return rgb.size


# ---------------------------------------------------------------------------
# Chart 1: Exploitability Trajectory & Portfolio Effective Support (R8 -> Latest)
# ---------------------------------------------------------------------------

def render_exploitability_trajectory(
    points: Sequence[MilestonePoint],
    out_path: Path,
    scale: int = 2,
) -> Tuple[int, int]:
    """Render Chart 1: Dark-theme R8 -> Latest exploitability & eff_support trajectory."""
    W, H = 1920, 1040
    cv = Canvas2D(W, H, scale=scale)

    last_short = points[-1].short_label
    cv.text(
        48, 26,
        f"PSRO Exploitability & Portfolio Diversity Trajectory (R8 -> {last_short})",
        style="bold", size=25, color=TEXT_PRIMARY,
    )
    cv.text(
        48, 61,
        "Exact Simplex LP deploy_minimax (Post-Main & Post-Admission End) vs. Worst Fresh 85.2M Offside Exploiter WR% and Effective Support",
        style="regular", size=13.5, color=TEXT_SECONDARY,
    )

    # Legend bar
    leg_y = 98.0
    leg_items = [
        ("Worst Fresh 85.2M Exploiter WR%", CRIMSON_BRIGHT, "diamond"),
        ("End deploy_minimax (Exact LP)", AMBER_BRIGHT, "square"),
        ("Post-Main deploy_minimax (Exact LP)", BLUE_BRIGHT, "circle"),
        ("Second Fresh Exploiter (self/cross)", CRIMSON_BRIGHT, "hollow_circle"),
    ]
    lx = 48.0
    for lbl, col, shp in leg_items:
        if shp != "hollow_circle":
            cv.line(lx, leg_y, lx + 26, leg_y, col, 2.8)
        cv.marker(lx + 13, leg_y, shp, 5.6, col, outline=BG_OUTER, outline_width=1.6)
        cv.text(lx + 34, leg_y, lbl, style="semibold", size=11.5, color=TEXT_PRIMARY, ha="left", va="center")
        tw, _ = cv.text_size(lbl, style="semibold", size=11.5)
        lx += 34 + tw + 30

    # Panel geometry (extra right margin for crisp reference gate pills)
    plot_x0, plot_x1 = 104.0, W - 208.0
    top_y0, top_y1 = 158.0, 612.0
    bot_y0, bot_y1 = 668.0, 898.0

    cv.rounded_rect(plot_x0, top_y0, plot_x1, top_y1, radius=8.0, fill=BG_PANEL, outline=BORDER_STRONG, width=1.2)
    cv.rounded_rect(plot_x0, bot_y0, plot_x1, bot_y1, radius=8.0, fill=BG_PANEL, outline=BORDER_STRONG, width=1.2)

    n = len(points)
    pad_x = 76.0
    xs = [
        plot_x0 + pad_x + (plot_x1 - plot_x0 - 2 * pad_x) * (i / max(1, n - 1))
        for i in range(n)
    ]

    def y_top(wr: float) -> float:
        return top_y1 - ((wr - 40.0) / (108.0 - 40.0)) * (top_y1 - top_y0)

    max_eff = max(3.6, max(max(p.post_main_eff_support, p.end_eff_support) for p in points) + 0.55)
    eff_ceil = math.ceil(max_eff * 2.0) / 2.0

    def y_bot(eff: float) -> float:
        return bot_y1 - (eff / eff_ceil) * (bot_y1 - bot_y0)

    # Shaded target zones (<= 58% cyan-tinted, 58%-65% emerald-tinted, 65%-68% amber-tinted)
    cv.rect(plot_x0 + 1, y_top(58.0), plot_x1 - 1, top_y1 - 1, fill=(14, 38, 48, 120))
    cv.rect(plot_x0 + 1, y_top(65.0), plot_x1 - 1, y_top(58.0), fill=(14, 42, 34, 110))
    cv.rect(plot_x0 + 1, y_top(68.0), plot_x1 - 1, y_top(65.0), fill=(48, 34, 14, 100))

    # Regime divider between single_map (R8-R9) and multi_map (R11+)
    split_idx = next((i for i, p in enumerate(points) if p.regime == "multi_map"), None)
    if split_idx is not None and split_idx > 0:
        div_x = 0.5 * (xs[split_idx - 1] + xs[split_idx])
        cv.rect(plot_x0 + 1, top_y0 + 1, div_x, top_y1 - 1, fill=(24, 33, 50, 95))
        cv.rect(plot_x0 + 1, bot_y0 + 1, div_x, bot_y1 - 1, fill=(24, 33, 50, 95))
        cv.dashed_line(div_x, top_y0, div_x, top_y1, BORDER_STRONG, 1.5, dash=6, gap=5)
        cv.dashed_line(div_x, bot_y0, div_x, bot_y1, BORDER_STRONG, 1.5, dash=6, gap=5)
        cv.pill(
            0.5 * (plot_x0 + div_x), top_y0 - 18,
            "Single-Map Offside PSRO",
            bg=BG_PANEL_ELEV, fg=TEXT_SECONDARY, border=BORDER_STRONG, size=10.5, ha="center", va="center",
        )
        cv.pill(
            0.5 * (div_x + plot_x1), top_y0 - 18,
            f"Multi-Map QRE-PSRO (M=24 -> M=32, Orthogonal & 2-Round Mini-PSRO through {last_short})",
            bg=BLUE_BG, fg=BLUE_BRIGHT, border=BLUE_MAIN, size=10.5, ha="center", va="center",
        )

    # Top panel horizontal grid & Y ticks
    for yv in (45, 50, 60, 70, 80, 90, 100):
        yy = y_top(yv)
        if yv == 50:
            cv.dashed_line(plot_x0, yy, plot_x1, yy, BORDER_STRONG, 1.4, dash=4, gap=4)
        else:
            cv.line(plot_x0, yy, plot_x1, yy, GRID_MAJOR, 1.0)
        cv.text(plot_x0 - 12, yy, f"{yv}%", style="semibold" if yv == 50 else "regular", size=11.5, color=TEXT_SECONDARY, ha="right", va="center")

    # Reference lines: <=68% Release, <=65% Stretch, <=58% End LP Target, 50% Exact Nash
    y_68 = y_top(68.0)
    y_65 = y_top(65.0)
    y_58 = y_top(58.0)
    y_50 = y_top(50.0)
    cv.dashed_line(plot_x0, y_68, plot_x1, y_68, AMBER_MAIN, 2.0, dash=9, gap=5)
    cv.dashed_line(plot_x0, y_65, plot_x1, y_65, EMERALD_BRIGHT, 2.0, dash=9, gap=5)
    cv.dashed_line(plot_x0, y_58, plot_x1, y_58, CYAN_BRIGHT, 2.0, dash=7, gap=5)

    # Right-margin reference pills (explicit vertical separation so ZERO overlap!)
    pill_x = plot_x1 + 14.0
    cv.line(plot_x1, y_68, pill_x - 2, y_68 - 7, AMBER_MAIN, 1.2)
    cv.pill(pill_x, y_68 - 7, "Release <= 68%", bg=AMBER_BG, fg=AMBER_BRIGHT, border=AMBER_MAIN, size=10.5, ha="left", va="center")

    cv.line(plot_x1, y_65, pill_x - 2, y_65 + 7, EMERALD_BRIGHT, 1.2)
    cv.pill(pill_x, y_65 + 7, "Stretch <= 65%", bg=EMERALD_BG, fg=EMERALD_BRIGHT, border=EMERALD, size=10.5, ha="left", va="center")

    cv.line(plot_x1, y_58, pill_x - 2, y_58, CYAN_BRIGHT, 1.2)
    cv.pill(pill_x, y_58, "End LP Target <= 58%", bg=CYAN_BG, fg=CYAN_BRIGHT, border=CYAN_BRIGHT, size=10.5, ha="left", va="center")

    cv.text(pill_x, y_50, "50% Exact Nash", style="semibold", size=10.5, color=TEXT_MUTED, ha="left", va="center")

    # Vertical guide lines
    for x in xs:
        cv.line(x, top_y0, x, top_y1, GRID_LINE, 1.0)
        cv.line(x, bot_y0, x, bot_y1, GRID_LINE, 1.0)

    # Plot curves
    pts_pm = [(xs[i], y_top(points[i].post_main_minimax_pct)) for i in range(n)]
    pts_end = [(xs[i], y_top(points[i].end_minimax_pct)) for i in range(n)]
    pts_exp = [(xs[i], y_top(points[i].worst_exp_wr_pct)) for i in range(n)]

    cv.polyline(pts_pm, BLUE_BRIGHT, 3.2)
    cv.polyline(pts_end, AMBER_BRIGHT, 3.2)
    cv.polyline(pts_exp, CRIMSON_BRIGHT, 3.4)

    # Secondary exploiter hollow markers
    for i, p in enumerate(points):
        if p.other_exp_wr_pct is not None and p.other_exp_wr_pct >= 42.0:
            yo = y_top(p.other_exp_wr_pct)
            cv.dashed_line(xs[i], y_top(p.worst_exp_wr_pct), xs[i], yo, (248, 113, 113, 150), 1.2, dash=3, gap=3)
            cv.marker(xs[i], yo, "hollow_circle", 5.0, CRIMSON_BRIGHT)

    # Primary markers & collision-free backed value labels
    for i, p in enumerate(points):
        x = xs[i]
        yp, ye, yx = pts_pm[i][1], pts_end[i][1], pts_exp[i][1]
        cv.marker(x, yp, "circle", 7.0, BLUE_BRIGHT, outline=BG_OUTER, outline_width=2.0)
        cv.marker(x, ye, "square", 6.8, AMBER_BRIGHT, outline=BG_OUTER, outline_width=2.0)
        cv.marker(x, yx, "diamond", 7.4, CRIMSON_BRIGHT, outline=BG_OUTER, outline_width=2.0)

        # Exploiter label cleanly above diamond
        exp_lbl_y = max(top_y0 + 14.0, yx - 18.0)
        cv.backed_text(x, exp_lbl_y, f"{p.worst_exp_wr_pct:.1f}%", style="bold", size=11.0, color=CRIMSON_BRIGHT, ha="center", va="bottom")

        # End LP label: avoid collision with exploiter or Post-Main
        if abs(p.worst_exp_wr_pct - p.end_minimax_pct) < 6.0:
            # e.g., R12 (98.4% vs 99.4%): place cleanly left of peak in open space
            cv.backed_text(x - 18.0, ye - 2.0, f"{p.end_minimax_pct:.1f}%", style="bold", size=11.0, color=AMBER_BRIGHT, ha="right", va="center")
        elif abs(p.end_minimax_pct - p.post_main_minimax_pct) < 9.0:
            cv.backed_text(x, ye - 16.0, f"{p.end_minimax_pct:.1f}%", style="bold", size=11.0, color=AMBER_BRIGHT, ha="center", va="bottom")
        elif p.end_minimax_pct < 66.5:
            cv.backed_text(x, ye + 15.0, f"{p.end_minimax_pct:.1f}%", style="bold", size=11.0, color=AMBER_BRIGHT, ha="center", va="top")
        else:
            # Check if other exploiter hollow circle sits right below End marker
            other_near_below = (
                p.other_exp_wr_pct is not None
                and 0.0 <= (p.end_minimax_pct - p.other_exp_wr_pct) <= 7.0
            )
            if other_near_below:
                cv.backed_text(x, ye - 16.0, f"{p.end_minimax_pct:.1f}%", style="bold", size=11.0, color=AMBER_BRIGHT, ha="center", va="bottom")
            else:
                cv.backed_text(x, ye + 15.0, f"{p.end_minimax_pct:.1f}%", style="bold", size=11.0, color=AMBER_BRIGHT, ha="center", va="top")

        # Post-Main Exact LP label cleanly below marker (or above if close to bottom)
        pm_dy = 15.0 if p.post_main_minimax_pct <= 58.0 else -15.0
        cv.backed_text(
            x, yp + pm_dy,
            f"{p.post_main_minimax_pct:.1f}%",
            style="bold", size=11.0, color=BLUE_BRIGHT,
            ha="center", va="top" if pm_dy > 0 else "bottom",
        )

    # Dynamic latest-gen End delta pill (between second-to-last and last gen)
    if n >= 2:
        prev_p, last_p = points[-2], points[-1]
        d_end = last_p.end_minimax_pct - prev_p.end_minimax_pct
        mid_x = 0.5 * (xs[-2] + xs[-1])
        mid_y = 0.5 * (y_top(prev_p.end_minimax_pct) + y_top(last_p.end_minimax_pct)) - 22.0
        is_good = d_end <= 0.0
        cv.pill(
            mid_x, mid_y,
            f"{last_p.key.upper()} End: {d_end:+.1f} pp",
            bg=EMERALD_BG if is_good else ROSE_BG,
            fg=EMERALD_BRIGHT if is_good else CRIMSON_BRIGHT,
            border=EMERALD if is_good else CRIMSON,
            size=10.5, ha="center", va="center",
        )

    cv.rotated_text(30, 0.5 * (top_y0 + top_y1), "Attacker Win Rate (%)", angle=90, style="bold", size=13.5, color=TEXT_PRIMARY)

    # --- Bottom Panel: Effective Support Grouped Bars ---
    eff_ticks = [round(v, 1) for v in np.arange(0.0, eff_ceil + 0.01, 1.0)]
    for ev in eff_ticks:
        yy = y_bot(ev)
        cv.line(plot_x0, yy, plot_x1, yy, GRID_MAJOR, 1.0)
        cv.text(plot_x0 - 12, yy, f"{ev:.1f}", style="regular", size=11.0, color=TEXT_SECONDARY, ha="right", va="center")

    y_eff_gate = y_bot(2.3)
    cv.dashed_line(plot_x0, y_eff_gate, plot_x1, y_eff_gate, VIOLET_BRIGHT, 2.0, dash=8, gap=5)
    cv.pill(pill_x, y_eff_gate, "Target eff_supp >= 2.3", bg=VIOLET_BG, fg=VIOLET_BRIGHT, border=VIOLET, size=10.5, ha="left", va="center")

    bar_w = min(40.0, (plot_x1 - plot_x0) / (n * 3.5))
    gap_b = 6.0
    for i, p in enumerate(points):
        x = xs[i]
        x_pm0, x_pm1 = x - bar_w - gap_b / 2.0, x - gap_b / 2.0
        y_pm = y_bot(p.post_main_eff_support)
        cv.rounded_rect(x_pm0, y_pm, x_pm1, bot_y1 - 1, radius=4.0, fill=BLUE_MAIN)
        cv.backed_text(0.5 * (x_pm0 + x_pm1), y_pm - 5, f"{p.post_main_eff_support:.2f}", style="bold", size=10.5, color=BLUE_BRIGHT, bg=(17, 24, 39, 230), ha="center", va="bottom", pad_x=3.0, pad_y=1.0)

        x_em0, x_em1 = x + gap_b / 2.0, x + bar_w + gap_b / 2.0
        y_em = y_bot(p.end_eff_support)
        cv.rounded_rect(x_em0, y_em, x_em1, bot_y1 - 1, radius=4.0, fill=TEAL_MAIN)
        cv.backed_text(0.5 * (x_em0 + x_em1), y_em - 5, f"{p.end_eff_support:.2f}", style="bold", size=10.5, color=TEAL_BRIGHT, bg=(17, 24, 39, 230), ha="center", va="bottom", pad_x=3.0, pad_y=1.0)

        # X-axis milestone label + sublabel
        is_last = (i == n - 1)
        cv.text(x, bot_y1 + 10, p.label, style="bold", size=11.5, color=EMERALD_BRIGHT if is_last else TEXT_PRIMARY, ha="center", va="top")
        cv.text(x, bot_y1 + 46, p.sublabel, style="regular", size=9.8, color=TEXT_MUTED, ha="center", va="top")

    cv.rotated_text(30, 0.5 * (bot_y0 + bot_y1), "Effective Support", angle=90, style="bold", size=13.5, color=TEXT_PRIMARY)
    cv.text(plot_x0 + 8, bot_y0 - 24, "Portfolio Diversity: Exact LP deploy_minimax Effective Support (1 / sum w_i^2)", style="bold", size=12.5, color=TEXT_PRIMARY)

    bx = plot_x1 - 356
    cv.rounded_rect(bx, bot_y0 - 22, bx + 14, bot_y0 - 10, radius=2.5, fill=BLUE_MAIN)
    cv.text(bx + 20, bot_y0 - 16, "Post-Main Exact eff_supp", style="semibold", size=10.5, color=TEXT_SECONDARY, ha="left", va="center")
    cv.rounded_rect(bx + 196, bot_y0 - 22, bx + 210, bot_y0 - 10, radius=2.5, fill=TEAL_MAIN)
    cv.text(bx + 216, bot_y0 - 16, "End Exact eff_supp", style="semibold", size=10.5, color=TEXT_SECONDARY, ha="left", va="center")

    gens_str = ", ".join(p.key.upper() for p in points)
    cv.text(
        48, H - 18,
        f"Sources: committed PSRO scorecards & stage{{2,3}}_summary.json across {gens_str} (400 mirrored Offside games/pair; exact simplex LP; BF = Basin-Floored).",
        style="regular", size=10.0, color=TEXT_MUTED, va="bottom",
    )

    return cv.save(out_path)


# ---------------------------------------------------------------------------
# Chart 2: Curated Apex-Per-Gen Multi-Map & V4 Benchmark Heatmap
# ---------------------------------------------------------------------------

def render_multimap_v4_heatmap(
    roster: Sequence[NormalizedModelAudit],
    out_path: Path,
    scale: int = 2,
) -> Tuple[int, int]:
    """Render Chart 2: Dark-theme apex-per-gen comparison heatmap across all core suites."""
    n_models = len(roster)
    columns = [
        ("v4_ho", "3-HO V4\n(1,200g)", "offside"),
        ("gauntlet", "10-Bot\n(2,000g)", "offside"),
        ("off_dfa", "Offside\nDfaRef", "offside"),
        ("ood9", "OOD9\n(900g)", "multimap"),
        ("ood25", "OOD25\n(2,500g)", "multimap"),
        ("bloon_circles", "Bloon\nCircles", "multimap"),
        ("battle_park", "Battle Park\n(DfaRef)", "multimap"),
        ("fork_c3", "Fork vs\nc3_t256", "forks"),
        ("fork_rlock", "Fork vs\nRandLock", "forks"),
    ]
    n_cols = len(columns)

    cell_w = 132.0
    cell_h = 74.0
    group_gap = 18.0
    left_margin = 248.0
    right_margin = 48.0
    top_margin = 186.0
    bottom_margin = 148.0

    # Compute X position per column with subtle inter-group gaps
    col_xs: List[float] = []
    cur_x = left_margin
    for j, (_, _, grp) in enumerate(columns):
        if j > 0 and columns[j - 1][2] != grp:
            cur_x += group_gap
        col_xs.append(cur_x)
        cur_x += cell_w
    grid_x1 = cur_x

    W = int(round(grid_x1 + right_margin))
    H = int(round(top_margin + n_models * cell_h + bottom_margin))
    cv = Canvas2D(W, H, scale=scale)

    first_m = roster[0].gen_key.upper()
    last_m = roster[-1].gen_key.upper()
    latest_apex = roster[-1]

    cv.text(
        48, 26,
        f"Multi-Map, V4 & Mirror-Balanced Fork Progression Heatmap ({first_m} -> {last_m} Apex Roster)",
        style="bold", size=24, color=TEXT_PRIMARY,
    )
    cv.text(
        48, 60,
        "Curated apex generalist per generation across Offside V4/Bots, strictly held-out OOD9/OOD25/hard maps, and R16-R28 mirror-balanced forks (95% CIs / sub-splits shown).",
        style="regular", size=13.0, color=TEXT_SECONDARY,
    )

    # Group header pills above columns
    group_defs = [
        ("offside", "Offside Core Suites", BLUE_BG, BLUE_BRIGHT, BLUE_MAIN),
        ("multimap", "Strictly Held-Out Multi-Map (0% Leakage)", EMERALD_BG, EMERALD_BRIGHT, EMERALD),
        ("forks", "R16-R28 Forks (400g Mirr.)", VIOLET_BG, VIOLET_BRIGHT, VIOLET),
    ]
    for gkey, gtitle, gbg, gfg, gbd in group_defs:
        idxs = [j for j, c in enumerate(columns) if c[2] == gkey]
        if idxs:
            gx0 = col_xs[idxs[0]]
            gx1 = col_xs[idxs[-1]] + cell_w
            cv.rounded_rect(gx0, top_margin - 84, gx1, top_margin - 56, radius=6.0, fill=gbg, outline=gbd, width=1.2)
            cv.text(0.5 * (gx0 + gx1), top_margin - 70, gtitle, style="bold", size=11.0, color=gfg, ha="center", va="center")

    # Column labels
    for j, (ckey, clbl, _) in enumerate(columns):
        cx = col_xs[j] + cell_w / 2.0
        col = AMBER_BRIGHT if ckey in ("ood25", "bloon_circles") else TEXT_PRIMARY
        cv.text(cx, top_margin - 12, clbl, style="bold" if ckey in ("ood25", "ood9", "bloon_circles") else "semibold", size=11.5, color=col, ha="center", va="bottom")

    # Draw rows
    for i, aud in enumerate(roster):
        y0 = top_margin + i * cell_h
        y1 = y0 + cell_h
        ym = 0.5 * (y0 + y1)
        is_latest = (i == n_models - 1)

        # Row header background for latest apex
        if is_latest:
            cv.rounded_rect(36, y0 + 4, left_margin - 12, y1 - 4, radius=6.0, fill=EMERALD_BG, outline=EMERALD, width=1.4)

        cv.text(
            left_margin - 22, ym - 10,
            aud.label,
            style="bold" if is_latest else "semibold",
            size=14.0,
            color=EMERALD_BRIGHT if is_latest else TEXT_PRIMARY,
            ha="right", va="center",
        )
        cv.text(
            left_margin - 22, ym + 12,
            aud.tag,
            style="semibold" if is_latest else "regular",
            size=10.5,
            color=EMERALD_BRIGHT if is_latest else TEXT_MUTED,
            ha="right", va="center",
        )

        # Cell data lookup
        cells: List[Tuple[Optional[float], str, str]] = [
            (aud.v4_ho_pct, f"{aud.v4_ho_pct:.1f}%", f"[{aud.v4_ho_ci[0]:.0f}, {aud.v4_ho_ci[1]:.0f}]"),
            (aud.gauntlet_pct, f"{aud.gauntlet_pct:.1f}%", f"[{aud.gauntlet_ci[0]:.0f}, {aud.gauntlet_ci[1]:.0f}]"),
            (aud.offside_dfaref_pct, f"{aud.offside_dfaref_pct:.1f}%", f"[{aud.offside_dfaref_ci[0]:.0f}, {aud.offside_dfaref_ci[1]:.0f}]"),
            (aud.ood9_pct, f"{aud.ood9_pct:.2f}%", f"[{aud.ood9_ci[0]:.1f}, {aud.ood9_ci[1]:.1f}]"),
            (
                aud.ood25_pct,
                f"{aud.ood25_pct:.2f}%" if aud.ood25_pct is not None else "—",
                f"[{aud.ood25_ci[0]:.1f}, {aud.ood25_ci[1]:.1f}]" if aud.ood25_ci is not None else "Pre-OOD25",
            ),
            (
                aud.bloon_circles_pct,
                f"{aud.bloon_circles_pct:.1f}%",
                f"GM {aud.bloon_circles_gm:.0f} / PF {aud.bloon_circles_pf:.0f}" if aud.bloon_circles_gm is not None and aud.bloon_circles_pf is not None else "100g OOD",
            ),
            (
                aud.battle_park_dfaref_pct,
                f"{aud.battle_park_dfaref_pct:.1f}%",
                f"OOD: {aud.battle_park_ood_pct:.0f}%" if aud.battle_park_ood_pct is not None else "DfaRef 100g",
            ),
            (aud.fork_c3_pct, f"{aud.fork_c3_pct:.1f}%", f"[{aud.fork_c3_ci[0]:.0f}, {aud.fork_c3_ci[1]:.0f}]"),
            (aud.fork_rlock_pct, f"{aud.fork_rlock_pct:.1f}%", f"[{aud.fork_rlock_ci[0]:.0f}, {aud.fork_rlock_ci[1]:.0f}]"),
        ]

        for j, (val, top_txt, sub_txt) in enumerate(cells):
            x0 = col_xs[j]
            x1 = x0 + cell_w
            ckey = columns[j][0]
            if val is None:
                bg = SLATE_CELL
                fg = TEXT_MUTED
                sub_fg = TEXT_MUTED
            else:
                bg = cmap_wr_dark(val)
                fg = auto_text_color(bg)
                sub_fg = (226, 232, 240) if fg == TEXT_PRIMARY else (30, 41, 59)

            border_col = GOLD_BORDER if (is_latest and ckey in ("ood25", "bloon_circles", "ood9")) else BG_OUTER
            border_w = 2.6 if (is_latest and ckey in ("ood25", "bloon_circles", "ood9")) else 1.8
            cv.rounded_rect(x0 + 2.0, y0 + 2.0, x1 - 2.0, y1 - 2.0, radius=5.0, fill=bg, outline=border_col, width=border_w)
            cv.text(0.5 * (x0 + x1), ym - 10, top_txt, style="bold", size=14.5, color=fg, ha="center", va="center")
            cv.text(0.5 * (x0 + x1), ym + 13, sub_txt, style="regular", size=10.0, color=sub_fg, ha="center", va="center")

    # Outer group frames
    grid_y1 = top_margin + n_models * cell_h
    for gkey, _, _, _, _ in group_defs:
        idxs = [j for j, c in enumerate(columns) if c[2] == gkey]
        if idxs:
            gx0 = col_xs[idxs[0]]
            gx1 = col_xs[idxs[-1]] + cell_w
            cv.rounded_rect(gx0 - 1, top_margin - 1, gx1 + 1, grid_y1 + 1, radius=6.0, outline=BORDER_STRONG, width=1.4)

    # Bottom colorbar + dynamic highlights callout box
    cb_y = grid_y1 + 36.0
    cv.colorbar_horizontal(left_margin, cb_y, 330.0, 16.0, cmap_wr_dark, ticks=(0, 25, 50, 75, 100), title="Win Rate (%)")

    note_x = left_margin + 366.0
    cv.rounded_rect(note_x, cb_y - 18, grid_x1, cb_y + 44, radius=8.0, fill=BG_PANEL, outline=BORDER_STRONG, width=1.2)
    prev_apex = roster[-2] if n_models >= 2 else latest_apex
    ood9_delta = latest_apex.ood9_pct - prev_apex.ood9_pct
    bc_delta = latest_apex.bloon_circles_pct - prev_apex.bloon_circles_pct
    ood25_str = f"OOD25 {latest_apex.ood25_pct:.2f}%" if latest_apex.ood25_pct is not None else "OOD25 N/A"
    ood25_delta_str = ""
    if latest_apex.ood25_pct is not None and prev_apex.ood25_pct is not None:
        ood25_delta_str = f" ({latest_apex.ood25_pct - prev_apex.ood25_pct:+.2f} pp vs {prev_apex.label})"

    cv.text(
        note_x + 16, cb_y - 7,
        f"Latest Apex ({latest_apex.label}): {ood25_str}{ood25_delta_str} | OOD9 {latest_apex.ood9_pct:.2f}% ({ood9_delta:+.2f} pp) | bloon_circles {latest_apex.bloon_circles_pct:.1f}% ({bc_delta:+.1f} pp).",
        style="bold", size=11.0, color=EMERALD_BRIGHT,
    )
    cv.text(
        note_x + 16, cb_y + 15,
        f"Battle Park DfaRef: {latest_apex.battle_park_dfaref_pct:.1f}%"
        + (f" (OOD GM/PF: {latest_apex.battle_park_ood_pct:.1f}%)" if latest_apex.battle_park_ood_pct is not None else "")
        + f" | Mirror-Balanced Forks: {latest_apex.fork_c3_pct:.1f}% vs c3_t256, {latest_apex.fork_rlock_pct:.1f}% vs RandLock.",
        style="regular", size=10.5, color=TEXT_SECONDARY,
    )

    cv.text(
        48, H - 18,
        "Sources: logs/r13_orthogonal/audit/audit_summary.json (R11-R13) & per-model v5_r14_multimap_acceptance_v1 audits (R14+). DfaRef parity: R11-R13 v2026.3, R14 v2026.4, R15-R16 BRF/ZOMG v2026.5.",
        style="regular", size=10.0, color=TEXT_MUTED, va="bottom",
    )

    return cv.save(out_path)


# ---------------------------------------------------------------------------
# Chart 3: Parameterized Latest-Gen Portfolio Matrix & deploy_minimax
# ---------------------------------------------------------------------------

def render_portfolio_matrix(
    data: PortfolioMatrixData,
    out_path: Path,
    scale: int = 2,
) -> Tuple[int, int]:
    """Render Chart 3: Dark-theme parameterized latest-gen H2H payoff matrix & deploy_minimax."""
    n = len(data.ordered_labels)
    cell_w = min(52.0, max(38.0, 920.0 / max(1, n)))
    cell_h = min(42.0, max(32.0, 740.0 / max(1, n)))
    mat_x0 = 190.0
    mat_y0 = 236.0
    mat_w = n * cell_w
    mat_h = n * cell_h

    right_x0 = mat_x0 + mat_w + 42.0
    right_w = 700.0
    W = int(round(right_x0 + right_w + 42.0))
    H = int(round(max(mat_y0 + mat_h + 116.0, 990.0)))
    cv = Canvas2D(W, H, scale=scale)

    cv.text(
        42, 24,
        f"{data.gen_title} Portfolio: {n}x{n} Offside H2H Payoff Matrix & Exact deploy_minimax",
        style="bold", size=24, color=TEXT_PRIMARY,
    )
    cv.text(
        42, 58,
        f"Row WR% vs. Column (400 mirrored Offside games/pair). Gold frame: active End deploy_minimax defenders. Purple frame: fresh 85.2M {data.gen_slug.upper()} exploiters.",
        style="regular", size=13.0, color=TEXT_SECONDARY,
    )

    n_act, n_mains, n_end_cexp = data.block_splits
    blocks = [
        (0, n_act, "End Active Mains", AMBER_BG, AMBER_BRIGHT, AMBER_MAIN),
        (n_act, n_mains, "Other Mains", BLUE_BG, BLUE_BRIGHT, BLUE_MAIN),
        (n_mains, n_end_cexp, f"{data.gen_slug.upper()} Exps", VIOLET_BG, VIOLET_BRIGHT, VIOLET),
        (n_end_cexp, n, "Prior / Mini Exps", ROSE_BG, CRIMSON_BRIGHT, CRIMSON),
    ]
    for b0, b1, btitle, bbg, bfg, bbd in blocks:
        if b1 > b0:
            bx0 = mat_x0 + b0 * cell_w + 2
            bx1 = mat_x0 + b1 * cell_w - 2
            cv.rounded_rect(bx0, mat_y0 - 128, bx1, mat_y0 - 104, radius=5.0, fill=bbg, outline=bbd, width=1.1)
            if (bx1 - bx0) < 92:
                btitle = btitle.replace("Exps", "Exp")
            cv.text(0.5 * (bx0 + bx1), mat_y0 - 116, btitle, style="bold", size=10.0, color=bfg, ha="center", va="center")

    # Rotated column labels
    lbl_fs = 9.5 if n >= 18 else 10.5
    for j, lbl in enumerate(data.ordered_labels):
        cx = mat_x0 + (j + 0.5) * cell_w
        is_act = j < n_act
        is_cexp = n_mains <= j < n_end_cexp
        col = AMBER_BRIGHT if is_act else (VIOLET_BRIGHT if is_cexp else TEXT_SECONDARY)
        cv.rotated_text(cx - 1, mat_y0 - 52, lbl, angle=45, style="bold" if (is_act or is_cexp) else "semibold", size=lbl_fs, color=col, anchor="center")

    # Matrix cells & row labels
    cell_fs = 9.2 if n >= 18 else 10.2
    for i, rlbl in enumerate(data.ordered_labels):
        y0 = mat_y0 + i * cell_h
        y1 = y0 + cell_h
        ym = 0.5 * (y0 + y1)
        is_act = i < n_act
        is_cexp = n_mains <= i < n_end_cexp
        lcol = AMBER_BRIGHT if is_act else (VIOLET_BRIGHT if is_cexp else TEXT_SECONDARY)
        cv.text(mat_x0 - 10, ym, rlbl, style="bold" if (is_act or is_cexp) else "semibold", size=lbl_fs + 0.5, color=lcol, ha="right", va="center")

        for j in range(n):
            x0 = mat_x0 + j * cell_w
            x1 = x0 + cell_w
            v = data.matrix[i, j]
            if np.isnan(v):
                cv.rect(x0 + 0.7, y0 + 0.7, x1 - 0.7, y1 - 0.7, fill=SLATE_CELL, outline=BG_OUTER, width=1.0)
                cv.text(0.5 * (x0 + x1), ym, "—", style="semibold", size=cell_fs + 1.0, color=TEXT_MUTED, ha="center", va="center")
            else:
                bg = cmap_payoff_dark(v)
                fg = auto_text_color(bg)
                cv.rect(x0 + 0.7, y0 + 0.7, x1 - 0.7, y1 - 0.7, fill=bg, outline=BG_OUTER, width=1.0)
                is_cexp_block = (n_mains <= i < n_end_cexp) and (n_mains <= j < n_end_cexp)
                txt = f"{v:.1f}" if is_cexp_block else f"{v:.0f}"
                cv.text(0.5 * (x0 + x1), ym, txt, style="bold" if (is_act and j < n_act) or is_cexp_block else "semibold", size=cell_fs, color=fg, ha="center", va="center")

    # Block divider lines
    for split in (n_act, n_mains, n_end_cexp):
        if 0 < split < n:
            sx = mat_x0 + split * cell_w
            sy = mat_y0 + split * cell_h
            w = 2.4 if split in (n_mains, n_end_cexp) else 1.6
            col = TEXT_SECONDARY if split in (n_mains, n_end_cexp) else BORDER_STRONG
            cv.line(sx, mat_y0, sx, mat_y0 + mat_h, col, w)
            cv.line(mat_x0, sy, mat_x0 + mat_w, sy, col, w)

    # Highlight frames
    if n_act > 0:
        cv.rect(mat_x0 + 1, mat_y0 + 1, mat_x0 + n_act * cell_w - 1, mat_y0 + n_act * cell_h - 1, outline=GOLD_BORDER, width=3.0)
    if n_end_cexp > n_mains:
        cv.rect(
            mat_x0 + n_mains * cell_w + 1,
            mat_y0 + n_mains * cell_h + 1,
            mat_x0 + n_end_cexp * cell_w - 1,
            mat_y0 + n_end_cexp * cell_h - 1,
            outline=VIOLET_BRIGHT,
            width=3.0,
        )
    cv.rect(mat_x0, mat_y0, mat_x0 + mat_w, mat_y0 + mat_h, outline=BORDER_STRONG, width=1.6)

    # Colorbar beneath matrix
    cv.colorbar_horizontal(
        mat_x0, mat_y0 + mat_h + 34, 360.0, 15.0, cmap_payoff_dark,
        ticks=(0, 25, 50, 75, 100), title="Row Win Rate vs. Column (%)",
    )

    # -----------------------------------------------------------------------
    # Right Column Card 1: Exact LP deploy_minimax Support Weights
    # -----------------------------------------------------------------------
    card1_y0, card1_y1 = 104.0, 496.0
    cv.rounded_rect(right_x0, card1_y0, right_x0 + right_w, card1_y1, radius=10.0, fill=BG_PANEL, outline=BORDER_STRONG, width=1.3)
    cv.text(right_x0 + 20, card1_y0 + 14, "Exact LP deploy_minimax Support Weights (Post-Main vs. End)", style="bold", size=14.5, color=TEXT_PRIMARY)

    # KPI pills (2 rows if basin-floored info is also available)
    cv.pill(
        right_x0 + 20, card1_y0 + 50,
        f"Post-Main LP: {data.post_main_exact_minimax_pct:.2f}% | eff={data.post_main_exact_eff:.2f}",
        bg=BLUE_BG, fg=BLUE_BRIGHT, border=BLUE_MAIN, size=10.5, ha="left", va="center",
    )
    cv.pill(
        right_x0 + 356, card1_y0 + 50,
        f"End LP: {data.end_minimax_pct:.2f}% | eff={data.end_eff_support:.2f}",
        bg=TEAL_BG, fg=TEAL_BRIGHT, border=TEAL_MAIN, size=10.5, ha="left", va="center",
    )
    bf_notes: List[str] = []
    if data.post_main_bf_minimax_pct is not None and data.post_main_bf_eff is not None:
        bf_notes.append(f"Basin-Floored Post-Main: {data.post_main_bf_minimax_pct:.2f}% (eff={data.post_main_bf_eff:.2f})")
    if data.end_bf_minimax_pct is not None and data.end_bf_eff is not None:
        bf_notes.append(f"Basin-Floored End: {data.end_bf_minimax_pct:.2f}% (eff={data.end_bf_eff:.2f})")
    if bf_notes:
        cv.text(right_x0 + 20, card1_y0 + 72, " | ".join(bf_notes), style="regular", size=10.0, color=TEXT_MUTED)

    # Union of active defenders (sorted by max weight desc, up to 8 rows for clean layout)
    union_defs = sorted(
        set(data.post_main_exact_weights.keys()) | set(data.end_weights.keys()),
        key=lambda k: (-max(data.end_weights.get(k, 0.0), data.post_main_exact_weights.get(k, 0.0)), k),
    )[:8]

    bx0 = right_x0 + 152.0
    bx1 = right_x0 + right_w - 64.0
    max_w_val = max(
        50.0,
        math.ceil(
            max(
                [data.post_main_exact_weights.get(k, 0.0) * 100.0 for k in union_defs]
                + [data.end_weights.get(k, 0.0) * 100.0 for k in union_defs]
                + [50.0]
            ) / 10.0
        ) * 10.0,
    )
    bars_top = card1_y0 + (96.0 if bf_notes else 82.0)
    bars_bot = card1_y1 - 34.0
    row_step = (bars_bot - bars_top) / max(1, len(union_defs))

    tick_step = 10 if max_w_val <= 60 else 20
    for pct in range(0, int(max_w_val) + 1, tick_step):
        gx = bx0 + (pct / max_w_val) * (bx1 - bx0)
        cv.line(gx, bars_top - 4, gx, bars_bot + 4, GRID_MAJOR, 1.0)
        cv.text(gx, bars_bot + 8, f"{pct}%", style="regular", size=9.8, color=TEXT_MUTED, ha="center", va="top")

    bh = min(11.0, max(7.5, (row_step - 10.0) / 2.0))
    for idx, dname in enumerate(union_defs):
        ry = bars_top + idx * row_step + 3.0
        pm_w = data.post_main_exact_weights.get(dname, 0.0) * 100.0
        en_w = data.end_weights.get(dname, 0.0) * 100.0
        cv.text(bx0 - 10, ry + bh + 1.5, dname, style="bold" if en_w > 5.0 else "semibold", size=10.5, color=TEXT_PRIMARY, ha="right", va="center")

        if pm_w > 0.05:
            x_end = bx0 + min(1.0, pm_w / max_w_val) * (bx1 - bx0)
            cv.rounded_rect(bx0, ry, x_end, ry + bh, radius=2.5, fill=BLUE_MAIN)
            cv.text(x_end + 6, ry + bh / 2.0, f"{pm_w:.1f}%", style="bold", size=9.8, color=BLUE_BRIGHT, ha="left", va="center")
        else:
            cv.text(bx0 + 4, ry + bh / 2.0, "0.0%", style="regular", size=9.0, color=TEXT_MUTED, ha="left", va="center")

        if en_w > 0.05:
            x_end = bx0 + min(1.0, en_w / max_w_val) * (bx1 - bx0)
            cv.rounded_rect(bx0, ry + bh + 3.0, x_end, ry + 2 * bh + 3.0, radius=2.5, fill=TEAL_MAIN)
            cv.text(x_end + 6, ry + 1.5 * bh + 3.0, f"{en_w:.1f}%", style="bold", size=9.8, color=TEAL_BRIGHT, ha="left", va="center")
        else:
            cv.text(bx0 + 4, ry + 1.5 * bh + 3.0, "0.0%", style="regular", size=9.0, color=TEXT_MUTED, ha="left", va="center")

    # -----------------------------------------------------------------------
    # Right Column Card 2: Top-3 Active Support Core (RPS / Payoff Graph)
    # -----------------------------------------------------------------------
    card2_y0, card2_y1 = 512.0, 774.0
    cv.rounded_rect(right_x0, card2_y0, right_x0 + right_w, card2_y1, radius=10.0, fill=BG_PANEL, outline=GOLD_BORDER, width=1.5)
    tri_hdr = (
        f"Post-Main Top-3 Active Support: Rock-Paper-Scissors Cycle ({data.post_main_exact_minimax_pct:.2f}% LP)"
        if data.tri_is_cycle
        else f"Top-3 Active Support Payoff Graph ({data.post_main_exact_minimax_pct:.2f}% Post-Main LP)"
    )
    cv.text(right_x0 + 20, card2_y0 + 14, tri_hdr, style="bold", size=13.5, color=AMBER_BRIGHT)

    if len(data.tri_nodes) == 3:
        cx_tri = right_x0 + right_w * 0.50
        pos_list = [
            (cx_tri, card2_y0 + 78.0),
            (right_x0 + right_w - 154.0, card2_y1 - 46.0),
            (right_x0 + 154.0, card2_y1 - 46.0),
        ]
        node_pos = {data.tri_nodes[k]: pos_list[k] for k in range(3)}
        node_styles = [
            (EMERALD_BG, EMERALD_BRIGHT, EMERALD),
            (BLUE_BG, BLUE_BRIGHT, BLUE_MAIN),
            (AMBER_BG, AMBER_BRIGHT, AMBER_MAIN),
        ]
        node_style_map = {data.tri_nodes[k]: node_styles[k] for k in range(3)}

        # Draw directed edges with exact ray-box intersection for uniform 8px clearance
        box_hw, box_hh = 82.0 + 8.0, 24.0 + 8.0
        for src, dst, wr in data.tri_edges:
            x0, y0 = node_pos[src]
            x1, y1 = node_pos[dst]
            dx, dy = x1 - x0, y1 - y0
            dist = math.hypot(dx, dy)
            ux, uy = dx / dist, dy / dist
            t_trim = min(
                box_hw / max(1e-6, abs(ux)),
                box_hh / max(1e-6, abs(uy)),
            )
            ax0, ay0 = x0 + ux * t_trim, y0 + uy * t_trim
            ax1, ay1 = x1 - ux * t_trim, y1 - uy * t_trim
            cv.arrow(ax0, ay0, ax1, ay1, CYAN_BRIGHT, width=2.8, head_len=12.0, head_half_w=6.0)

            # Offset pill cleanly outside triangle center
            mx, my = 0.5 * (ax0 + ax1), 0.5 * (ay0 + ay1)
            tcx = sum(p[0] for p in pos_list) / 3.0
            tcy = sum(p[1] for p in pos_list) / 3.0
            vx, vy = mx - tcx, my - tcy
            vlen = max(1e-6, math.hypot(vx, vy))
            ox, oy = (vx / vlen) * 44.0, (vy / vlen) * 20.0
            cv.pill(mx + ox, my + oy, f"beats {wr:.1f}%", bg=CYAN_BG, fg=CYAN_BRIGHT, border=CYAN_BRIGHT, size=10.0, ha="center", va="center")

        # Draw nodes
        for nm in data.tri_nodes:
            nx, ny = node_pos[nm]
            nbg, nfg, nbd = node_style_map[nm]
            w_pm = data.post_main_exact_weights.get(nm, 0.0) * 100.0
            w_en = data.end_weights.get(nm, 0.0) * 100.0
            cv.rounded_rect(nx - 82, ny - 24, nx + 82, ny + 24, radius=8.0, fill=nbg, outline=nbd, width=1.8)
            cv.text(nx, ny - 7, nm, style="bold", size=11.5, color=nfg, ha="center", va="center")
            cv.text(nx, ny + 10, f"PM {w_pm:.1f}% | End {w_en:.1f}%", style="semibold", size=9.5, color=TEXT_SECONDARY, ha="center", va="center")

    # -----------------------------------------------------------------------
    # Right Column Card 3: Fresh Stage-3 Dual-Basin Exploiters Summary
    # -----------------------------------------------------------------------
    card3_y0 = 790.0
    card3_y1 = max(mat_y0 + mat_h, card3_y0 + 148.0)
    cv.rounded_rect(right_x0, card3_y0, right_x0 + right_w, card3_y1, radius=10.0, fill=BG_PANEL, outline=VIOLET, width=1.5)
    cv.text(right_x0 + 20, card3_y0 + 14, f"Stage-3 Fresh 85.2M Dual-Basin Exploiters ({data.gen_title})", style="bold", size=13.5, color=VIOLET_BRIGHT)

    for k, line in enumerate(data.exp_bullets[:3]):
        by = card3_y0 + 50.0 + k * 28.0
        cv.marker(right_x0 + 24, by, "circle", 3.6, VIOLET_BRIGHT, outline=VIOLET_BRIGHT, outline_width=1.0)
        cv.text(right_x0 + 36, by, line, style="regular", size=10.5, color=TEXT_PRIMARY, ha="left", va="center")

    # Add concise End Exact LP active support footer inside Card 3
    top_end = sorted(data.end_weights.items(), key=lambda t: -t[1])[:3]
    if top_end:
        top_str = ", ".join(f"{nm} {w*100:.1f}%" for nm, w in top_end)
        by_sum = card3_y0 + 50.0 + min(3, len(data.exp_bullets)) * 28.0 + 4.0
        if by_sum < card3_y1 - 12.0:
            cv.line(right_x0 + 20, by_sum - 14.0, right_x0 + right_w - 20, by_sum - 14.0, BORDER_SUBTLE, 1.0)
            cv.text(
                right_x0 + 20, by_sum,
                f"End Exact LP Anchor ({data.end_minimax_pct:.2f}%, {len(data.end_weights)} active): {top_str}",
                style="semibold", size=10.2, color=TEAL_BRIGHT, ha="left", va="center",
            )

    cv.text(
        42, H - 18,
        f"Sources: logs/{data.source_dir}/payoff_{{post_main,end}}_deploy_minimax.json, stage2_summary.json, stage3_summary.json.",
        style="regular", size=10.0, color=TEXT_MUTED, va="bottom",
    )

    return cv.save(out_path)


# ---------------------------------------------------------------------------
# Chart 4: Multi-Generation Progression Scorecard (generation_summary_cards.png)
# ---------------------------------------------------------------------------

def _draw_mini_trend_panel(
    cv: Canvas2D,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    title: str,
    x_labels: Sequence[str],
    series: Sequence[Tuple[str, Sequence[Optional[float]], Tuple[int, int, int]]],
    y_min: float,
    y_max: float,
    y_ticks: Sequence[float],
    ref_line: Optional[Tuple[float, str, Tuple[int, int, int]]] = None,
    ref_align: str = "left",
) -> None:
    """Render a compact dark-theme trend sparkline panel in the bottom scorecard strip."""
    cv.rounded_rect(x0, y0, x1, y1, radius=9.0, fill=BG_PANEL, outline=BORDER_STRONG, width=1.2)
    cv.text(x0 + 16, y0 + 12, title, style="bold", size=12.5, color=TEXT_PRIMARY)

    # Inline legend on second header line
    lx = x0 + 16.0
    ly = y0 + 36.0
    for sname, _, scol in series:
        cv.line(lx, ly, lx + 16, ly, scol, 2.5)
        cv.marker(lx + 8, ly, "circle", 3.5, scol, outline=BG_PANEL, outline_width=1.0)
        cv.text(lx + 21, ly, sname, style="semibold", size=9.8, color=TEXT_SECONDARY, ha="left", va="center")
        tw, _ = cv.text_size(sname, style="semibold", size=9.8)
        lx += 21 + tw + 16

    px0, px1 = x0 + 50.0, x1 - 58.0
    py0, py1 = y0 + 54.0, y1 - 30.0
    cv.rect(px0, py0, px1, py1, fill=BG_SUBTLE, outline=BORDER_SUBTLE, width=1.0)

    def ym(v: float) -> float:
        c = max(y_min, min(y_max, v))
        return py1 - ((c - y_min) / max(1e-9, y_max - y_min)) * (py1 - py0)

    for tv in y_ticks:
        yy = ym(tv)
        cv.line(px0, yy, px1, yy, GRID_MAJOR, 1.0)
        cv.text(px0 - 7, yy, f"{tv:.0f}%", style="regular", size=9.5, color=TEXT_MUTED, ha="right", va="center")

    if ref_line is not None:
        rv, rlbl, rcol = ref_line
        ry = ym(rv)
        cv.dashed_line(px0, ry, px1, ry, rcol, 1.4, dash=6, gap=4)
        if ref_align == "left":
            cv.backed_text(px0 + 6, ry - 4, rlbl, style="semibold", size=8.8, color=rcol, bg=(15, 21, 34, 230), ha="left", va="bottom", pad_x=3, pad_y=1)
        else:
            cv.backed_text(px1 - 6, ry - 4, rlbl, style="semibold", size=8.8, color=rcol, bg=(15, 21, 34, 230), ha="right", va="bottom", pad_x=3, pad_y=1)

    n = len(x_labels)
    xs = [px0 + 18.0 + (px1 - px0 - 36.0) * (i / max(1, n - 1)) for i in range(n)]
    for i, xl in enumerate(x_labels):
        cv.line(xs[i], py0, xs[i], py1, GRID_LINE, 1.0)
        cv.text(xs[i], py1 + 7, xl, style="semibold", size=9.8, color=TEXT_SECONDARY, ha="center", va="top")

    end_labels: List[Tuple[float, float, str, Tuple[int, int, int]]] = []
    for _, vals, scol in series:
        pts: List[Tuple[float, float]] = []
        valid_pairs: List[Tuple[int, float]] = []
        for i, v in enumerate(vals):
            if v is not None:
                pts.append((xs[i], ym(v)))
                valid_pairs.append((i, v))
        if len(pts) >= 2:
            cv.polyline(pts, scol, 2.5)
        for i, v in valid_pairs:
            cv.marker(xs[i], ym(v), "circle", 4.2, scol, outline=BG_PANEL, outline_width=1.4)
        if valid_pairs:
            li, lv = valid_pairs[-1]
            end_labels.append((ym(lv), xs[li], f"{lv:.1f}%", scol))

    # Collision-free right-gutter endpoint labels (enforces >= 15px vertical spacing!)
    end_labels.sort(key=lambda t: t[0])
    placed_ys: List[float] = []
    min_sep = 15.5
    for orig_y, _, _, _ in end_labels:
        ty = max(py0 + 8.0, min(py1 - 8.0, orig_y))
        if placed_ys and ty - placed_ys[-1] < min_sep:
            ty = placed_ys[-1] + min_sep
        placed_ys.append(ty)
    # Shift upward if bottom overflowed
    if placed_ys and placed_ys[-1] > py1 - 6.0:
        shift = placed_ys[-1] - (py1 - 6.0)
        placed_ys = [max(py0 + 7.0, y - shift) for y in placed_ys]
        for k in range(len(placed_ys) - 2, -1, -1):
            if placed_ys[k + 1] - placed_ys[k] < min_sep:
                placed_ys[k] = placed_ys[k + 1] - min_sep

    for (orig_y, ex, txt, scol), ly_fin in zip(end_labels, placed_ys):
        cv.line(ex + 5.0, orig_y, px1 + 5.0, ly_fin, scol, 1.1)
        cv.text(px1 + 8.0, ly_fin, txt, style="bold", size=9.5, color=scol, ha="left", va="center")


def render_generation_summary_cards(
    cards: Sequence[GenSummaryCardData],
    out_path: Path,
    scale: int = 2,
) -> Tuple[int, int]:
    """Render Chart 4: Dark-theme multi-generation progression scorecard."""
    W, H = 1920, 1080
    cv = Canvas2D(W, H, scale=scale)

    latest = cards[-1]
    prev = cards[-2] if len(cards) >= 2 else latest
    first = cards[0]

    cv.text(
        44, 24,
        f"Multi-Generation Progression Scorecard ({first.gen_title} -> {latest.gen_title})",
        style="bold", size=25, color=TEXT_PRIMARY,
    )
    cv.text(
        44, 59,
        "Unified generation-by-generation progression across Offside Exact LP deploy_minimax, zero-leakage OOD9/OOD25 multi-map generalization, DfaRef, and R16-R28 forks.",
        style="regular", size=13.0, color=TEXT_SECONDARY,
    )

    # --- Top Headline KPI Strip (4 Cards for Latest Completed Generation) ---
    kpi_y0, kpi_y1 = 96.0, 206.0
    kpi_gap = 18.0
    kpi_w = (W - 88.0 - 3 * kpi_gap) / 4.0

    ood25_val = f"{latest.audit.ood25_pct:.2f}%" if latest.audit.ood25_pct is not None else f"{latest.audit.ood9_pct:.2f}%"
    ood25_sub = (
        f"OOD9 {latest.audit.ood9_pct:.2f}% ({latest.audit.ood9_pct - prev.audit.ood9_pct:+.2f}pp) | {latest.apex_model}"
        if latest.audit.ood25_pct is not None
        else f"Apex: {latest.apex_model}"
    )
    d_end = latest.milestone.end_minimax_pct - prev.milestone.end_minimax_pct
    kpis = [
        (
            f"{latest.gen_key.upper()} DEFAULT ROUTE OOD25",
            ood25_val,
            ood25_sub,
            EMERALD_BRIGHT,
            EMERALD_BG,
        ),
        (
            "HARD-MAP BREAKTHROUGH (BLOON CIRCLES)",
            f"{latest.audit.bloon_circles_pct:.1f}%",
            f"Best gen main: {latest.best_bloon_circles[0]} {latest.best_bloon_circles[1]:.1f}% | BP DfaRef {latest.audit.battle_park_dfaref_pct:.0f}%",
            CYAN_BRIGHT,
            CYAN_BG,
        ),
        (
            f"{latest.gen_key.upper()} END EXACT LP DEPLOY_MINIMAX",
            f"{latest.milestone.end_minimax_pct:.2f}%",
            f"{d_end:+.2f} pp vs {prev.gen_key.upper()} | eff={latest.milestone.end_eff_support:.2f} ({latest.n_active_end_defenders} active)",
            AMBER_BRIGHT,
            AMBER_BG,
        ),
        (
            f"{latest.gen_key.upper()} LATE-GAME FORK HIGHS (400G MIRR.)",
            f"{latest.best_c3_fork[1]:.1f}% / {latest.best_rlock_fork[1]:.1f}%",
            f"c3: {latest.best_c3_fork[0]} | RandLock: {latest.best_rlock_fork[0]}",
            VIOLET_BRIGHT,
            VIOLET_BG,
        ),
    ]
    for k, (klabel, kval, ksub, kcol, kbg) in enumerate(kpis):
        kx0 = 44.0 + k * (kpi_w + kpi_gap)
        kx1 = kx0 + kpi_w
        cv.rounded_rect(kx0, kpi_y0, kx1, kpi_y1, radius=10.0, fill=BG_PANEL, outline=kcol, width=1.4)
        cv.rounded_rect(kx0 + 1, kpi_y0 + 1, kx0 + 7, kpi_y1 - 1, radius=3.0, fill=kcol)
        cv.text(kx0 + 18, kpi_y0 + 14, klabel, style="bold", size=10.0, color=kcol)
        cv.text(kx0 + 18, kpi_y0 + 40, kval, style="bold", size=26.0, color=TEXT_PRIMARY)
        cv.text(kx0 + 18, kpi_y1 - 24, ksub, style="regular", size=10.2, color=TEXT_SECONDARY)

    # --- Middle Section: Generation Progression Cards Row (R11 -> Latest) ---
    cards_y0, cards_y1 = 228.0, 742.0
    n_cards = len(cards)
    card_gap = 14.0 if n_cards <= 7 else 10.0
    card_w = (W - 88.0 - (n_cards - 1) * card_gap) / max(1, n_cards)

    for i, c in enumerate(cards):
        cx0 = 44.0 + i * (card_w + card_gap)
        cx1 = cx0 + card_w
        accent = GEN_ACCENT_PALETTE[i % len(GEN_ACCENT_PALETTE)]
        border_col = EMERALD_BRIGHT if c.is_latest else BORDER_STRONG
        border_w = 2.0 if c.is_latest else 1.2
        cv.rounded_rect(cx0, cards_y0, cx1, cards_y1, radius=10.0, fill=BG_PANEL, outline=border_col, width=border_w)
        # Top colored accent bar
        cv.rounded_rect(cx0 + 1, cards_y0 + 1, cx1 - 1, cards_y0 + 8, radius=4.0, fill=EMERALD_BRIGHT if c.is_latest else accent)

        # Gen title & regime pill
        cv.text(cx0 + 14, cards_y0 + 18, c.gen_title, style="bold", size=16.0 if n_cards <= 7 else 14.5, color=EMERALD_BRIGHT if c.is_latest else TEXT_PRIMARY)
        if c.is_latest:
            cv.pill(cx1 - 12, cards_y0 + 27, "LATEST", bg=EMERALD_BG, fg=EMERALD_BRIGHT, border=EMERALD, size=8.8, pad_x=6, pad_y=2, ha="right", va="center")
        cv.text(cx0 + 14, cards_y0 + 42, c.regime_tag, style="semibold", size=10.0, color=accent)
        cv.text(cx0 + 14, cards_y0 + 58, f"Apex: {c.apex_model}", style="mono_bold", size=10.0, color=TEXT_SECONDARY)

        cv.line(cx0 + 12, cards_y0 + 78, cx1 - 12, cards_y0 + 78, BORDER_SUBTLE, 1.0)

        # Metrics rows inside card
        prev_c = cards[i - 1] if i > 0 else None
        rows: List[Tuple[str, str, Optional[str], Tuple[int, int, int]]] = []

        # 1. Post-Main Exact LP
        rows.append((
            "Post-Main LP",
            f"{c.milestone.post_main_minimax_pct:.1f}%",
            f"eff {c.milestone.post_main_eff_support:.2f}",
            BLUE_BRIGHT,
        ))
        # 2. End Exact LP (lower is better)
        end_d = None
        if prev_c is not None:
            de = c.milestone.end_minimax_pct - prev_c.milestone.end_minimax_pct
            end_d = f"{de:+.1f}pp"
        rows.append((
            "End Exact LP",
            f"{c.milestone.end_minimax_pct:.1f}%",
            end_d or f"eff {c.milestone.end_eff_support:.2f}",
            EMERALD_BRIGHT if c.milestone.end_minimax_pct <= 68.0 else (AMBER_BRIGHT if c.milestone.end_minimax_pct <= 75.0 else CRIMSON_BRIGHT),
        ))
        # 3. OOD9
        ood9_d = f"{c.audit.ood9_pct - prev_c.audit.ood9_pct:+.1f}pp" if prev_c is not None else "900g"
        rows.append(("OOD9 (900g)", f"{c.audit.ood9_pct:.1f}%", ood9_d, EMERALD_BRIGHT if c.audit.ood9_pct >= 90.0 else TEXT_PRIMARY))
        # 4. OOD25
        if c.audit.ood25_pct is not None:
            ood25_d = (
                f"{c.audit.ood25_pct - prev_c.audit.ood25_pct:+.1f}pp"
                if (prev_c is not None and prev_c.audit.ood25_pct is not None)
                else "2,500g"
            )
            rows.append(("OOD25 (2.5k)", f"{c.audit.ood25_pct:.2f}%", ood25_d, EMERALD_BRIGHT))
        else:
            rows.append(("OOD25 (2.5k)", "—", "Pre-R14", TEXT_MUTED))
        # 5. bloon_circles
        bc_d = f"{c.audit.bloon_circles_pct - prev_c.audit.bloon_circles_pct:+.1f}pp" if prev_c is not None else "100g"
        rows.append((
            "bloon_circles",
            f"{c.audit.bloon_circles_pct:.1f}%",
            bc_d,
            CYAN_BRIGHT if c.audit.bloon_circles_pct >= 65.0 else (AMBER_BRIGHT if c.audit.bloon_circles_pct >= 30.0 else CRIMSON_BRIGHT),
        ))
        # 6. battle_park DfaRef
        bp_sub = f"OOD {c.audit.battle_park_ood_pct:.0f}%" if c.audit.battle_park_ood_pct is not None else "DfaRef"
        rows.append(("battle_park", f"{c.audit.battle_park_dfaref_pct:.0f}%", bp_sub, EMERALD_BRIGHT if c.audit.battle_park_dfaref_pct >= 90.0 else AMBER_BRIGHT))
        # 7. 3-HO V4 & 10-Bot
        rows.append(("3-HO V4", f"{c.audit.v4_ho_pct:.1f}%", f"10B {c.audit.gauntlet_pct:.1f}%", TEXT_PRIMARY))
        # 8. Mirror-Balanced Forks
        rows.append(("Forks c3/RL", f"{c.audit.fork_c3_pct:.0f}/{c.audit.fork_rlock_pct:.0f}%", "400g mirr", VIOLET_BRIGHT))

        ry = cards_y0 + 90.0
        row_h = 38.0
        for rlbl, rval, rsub, rcol in rows:
            cv.text(cx0 + 14, ry + 8, rlbl, style="regular", size=10.0, color=TEXT_SECONDARY, ha="left", va="center")
            cv.text(cx1 - 14, ry + 4, rval, style="bold", size=12.0 if n_cards <= 7 else 11.0, color=rcol, ha="right", va="center")
            if rsub:
                cv.text(cx1 - 14, ry + 19, rsub, style="regular", size=8.8, color=TEXT_MUTED, ha="right", va="center")
            cv.line(cx0 + 14, ry + row_h - 4, cx1 - 14, ry + row_h - 4, GRID_LINE, 1.0)
            ry += row_h

        # Visual progress bars at bottom of each card (OOD9, bloon_circles, Minimax Defense = 100 - End LP)
        bar_x0 = cx0 + 14.0
        bar_x1 = cx1 - 14.0
        bw = bar_x1 - bar_x0
        bars_spec = [
            ("OOD9", c.audit.ood9_pct, EMERALD),
            ("Bloon Circles", c.audit.bloon_circles_pct, CYAN_BRIGHT),
            ("End Defense (100-LP)", max(0.0, 100.0 - c.milestone.end_minimax_pct), AMBER_MAIN),
        ]
        by = cards_y1 - 104.0
        for blbl, bval, bcol in bars_spec:
            cv.text(bar_x0, by, blbl, style="semibold", size=8.8, color=TEXT_MUTED, ha="left", va="top")
            cv.text(bar_x1, by, f"{bval:.1f}%", style="semibold", size=8.8, color=TEXT_SECONDARY, ha="right", va="top")
            track_y = by + 14.0
            cv.rounded_rect(bar_x0, track_y, bar_x1, track_y + 7.0, radius=3.5, fill=SLATE_CELL)
            fill_w = max(4.0, bw * max(0.0, min(1.0, bval / 100.0)))
            cv.rounded_rect(bar_x0, track_y, bar_x0 + fill_w, track_y + 7.0, radius=3.5, fill=bcol)
            by += 31.0

    # --- Bottom Section: 3 Compact Trend Sparkline Panels ---
    bot_y0, bot_y1 = 764.0, H - 38.0
    bot_gap = 18.0
    bot_w = (W - 88.0 - 2 * bot_gap) / 3.0
    x_lbls = [c.gen_key.upper() for c in cards]

    _draw_mini_trend_panel(
        cv,
        x0=44.0, y0=bot_y0, x1=44.0 + bot_w, y1=bot_y1,
        title="A. Zero-Leakage Multi-Map Generalization (OOD9 & OOD25)",
        x_labels=x_lbls,
        series=[
            ("OOD25 (2.5k)", [c.audit.ood25_pct for c in cards], EMERALD_BRIGHT),
            ("OOD9 (900g)", [c.audit.ood9_pct for c in cards], BLUE_BRIGHT),
        ],
        y_min=50.0, y_max=104.0,
        y_ticks=(55, 70, 85, 100),
        ref_line=(94.0, "Default Route Gate 94%", EMERALD),
        ref_align="left",
    )

    _draw_mini_trend_panel(
        cv,
        x0=44.0 + bot_w + bot_gap, y0=bot_y0, x1=44.0 + 2 * bot_w + bot_gap, y1=bot_y1,
        title="B. Hard Map & Mirror-Balanced Fork Scaling",
        x_labels=x_lbls,
        series=[
            ("bloon_circles", [c.audit.bloon_circles_pct for c in cards], CYAN_BRIGHT),
            ("Fork c3_t256", [c.audit.fork_c3_pct for c in cards], VIOLET_BRIGHT),
            ("Fork RandLock", [c.audit.fork_rlock_pct for c in cards], AMBER_BRIGHT),
        ],
        y_min=0.0, y_max=104.0,
        y_ticks=(0, 25, 50, 75, 100),
        ref_line=(50.0, "50% Parity", BORDER_STRONG),
        ref_align="right",
    )

    _draw_mini_trend_panel(
        cv,
        x0=44.0 + 2 * (bot_w + bot_gap), y0=bot_y0, x1=W - 44.0, y1=bot_y1,
        title="C. Offside Exact LP Exploitability (Lower Is Stronger)",
        x_labels=x_lbls,
        series=[
            ("End Exact LP", [c.milestone.end_minimax_pct for c in cards], AMBER_BRIGHT),
            ("Post-Main LP", [c.milestone.post_main_minimax_pct for c in cards], BLUE_BRIGHT),
        ],
        y_min=44.0, y_max=104.0,
        y_ticks=(50, 65, 80, 95),
        ref_line=(58.0, "End LP Target <= 58%", CYAN_BRIGHT),
        ref_align="right",
    )

    cv.text(
        44, H - 16,
        "Sources: committed PSRO stage summaries & official per-generation audits (R11-R13 legacy audit_summary.json; R14+ v5_r14_multimap_acceptance_v1).",
        style="regular", size=10.0, color=TEXT_MUTED, va="bottom",
    )

    return cv.save(out_path)


# ---------------------------------------------------------------------------
# CLI & Orchestration
# ---------------------------------------------------------------------------

def _resolve_optional_dir(arg_val: Optional[Path], default_path: Path, auto_discover: bool = True) -> Optional[Path]:
    if arg_val is not None:
        return arg_val.resolve()
    if auto_discover and (default_path / "stage2_summary.json").exists() and (default_path / "stage3_summary.json").exists():
        return default_path.resolve()
    return None


def generate_all_charts(
    r8_dir: Path,
    r11_dir: Path,
    r12_dir: Path,
    r13_dir: Path,
    out_dir: Path,
    r14_dir: Optional[Path] = None,
    r15_dir: Optional[Path] = None,
    r16_dir: Optional[Path] = None,
    r17_dir: Optional[Path] = None,
    r18_dir: Optional[Path] = None,
    portfolio_dir: Optional[Path] = None,
    custom_models: Optional[Sequence[str]] = None,
    scale: int = 2,
    charts: Optional[Sequence[str]] = None,
) -> Dict[str, Tuple[Path, Tuple[int, int]]]:
    """Generate selected (or all 4) dark-theme dashboard PNG charts."""
    alias_map = {
        "exploitability": "exploitability",
        "heatmap": "heatmap",
        "ood9": "heatmap",
        "multimap": "heatmap",
        "portfolio": "portfolio",
        "r13_matrix": "portfolio",
        "matrix": "portfolio",
        "summary_cards": "summary_cards",
        "cards": "summary_cards",
        "late_game": "summary_cards",
    }
    if charts:
        selected = {alias_map.get(c.strip().lower(), c.strip().lower()) for c in charts}
    else:
        selected = {"exploitability", "heatmap", "portfolio", "summary_cards"}

    extra_milestone_specs = [
        ("r14", "R14\n(Gen 5)", "R14 (Gen 5)", "4-Main OOD25", r14_dir),
        ("r15", "R15\n(Gen 6)", "R15 (Gen 6)", "Basin-Flr", r15_dir),
        ("r16", "R16\n(Gen 7)", "R16 (Gen 7)", "2-Rd Mini", r16_dir),
        ("r17", "R17\n(Gen 8)", "R17 (Gen 8)", "Gen-8 Jugg", r17_dir),
        ("r18", "R18\n(Gen 9)", "R18 (Gen 9)", "Gen-9 Fork", r18_dir),
    ]
    extra_audit_dirs: List[Tuple[str, Path]] = [
        (k, d) for k, _, _, _, d in extra_milestone_specs if d is not None and d.exists()
    ]

    out_dir.mkdir(parents=True, exist_ok=True)
    outputs: Dict[str, Tuple[Path, Tuple[int, int]]] = {}

    milestones = load_exploitability_trajectory(r8_dir, r11_dir, r12_dir, r13_dir, extra_milestone_specs)
    by_model, by_gen = collect_all_model_audits(r13_dir, extra_audit_dirs)
    roster = select_curated_apex_roster(by_model, by_gen, custom_models=custom_models)

    if "exploitability" in selected:
        p = out_dir / "exploitability_trajectory.png"
        dims = render_exploitability_trajectory(milestones, p, scale=scale)
        outputs["exploitability"] = (p, dims)

    if "heatmap" in selected and roster:
        p = out_dir / "multimap_v4_heatmap.png"
        dims = render_multimap_v4_heatmap(roster, p, scale=scale)
        outputs["heatmap"] = (p, dims)

    if "portfolio" in selected:
        # Pick explicit --portfolio-dir or latest completed gen with payoff_end_deploy_minimax.json
        target_port_dir = portfolio_dir
        if target_port_dir is None:
            for cand in (r18_dir, r17_dir, r16_dir, r15_dir, r14_dir, r13_dir):
                if (
                    cand is not None
                    and (cand / "payoff_end_deploy_minimax.json").exists()
                    and (cand / "payoff_post_main_deploy_minimax.json").exists()
                    and (cand / "stage2_summary.json").exists()
                    and (cand / "stage3_summary.json").exists()
                ):
                    target_port_dir = cand
                    break
        if target_port_dir is not None:
            pdata = load_portfolio_matrix_data(target_port_dir)
            p_generic = out_dir / "portfolio_matrix.png"
            dims = render_portfolio_matrix(pdata, p_generic, scale=scale)
            outputs["portfolio"] = (p_generic, dims)
            p_gen = out_dir / f"{pdata.gen_slug}_portfolio_matrix.png"
            dims_gen = render_portfolio_matrix(pdata, p_gen, scale=scale)
            outputs[f"{pdata.gen_slug}_portfolio"] = (p_gen, dims_gen)

    if "summary_cards" in selected and roster:
        gen_dirs_by_key: Dict[str, Path] = {
            "r11": r11_dir,
            "r12": r12_dir,
            "r13": r13_dir,
        }
        for k, d in extra_audit_dirs:
            gen_dirs_by_key[k] = d
        cards = build_generation_summary_cards(milestones, roster, by_gen, gen_dirs_by_key)
        if cards:
            p = out_dir / "generation_summary_cards.png"
            dims = render_generation_summary_cards(cards, p, scale=scale)
            outputs["summary_cards"] = (p, dims)

    return outputs


def build_arg_parser() -> argparse.ArgumentParser:
    default_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(
        description="Generate dark-theme R8-R16 (+ optional R17/R18) progression & portfolio dashboard PNGs."
    )
    ap.add_argument("--repo-root", type=Path, default=default_root, help="Repository root path.")
    ap.add_argument("--r8-dir", type=Path, default=None, help="Override logs/v5_nash_psro_r8 directory.")
    ap.add_argument("--r11-dir", type=Path, default=None, help="Override logs/r11_qre_psro directory.")
    ap.add_argument("--r12-dir", type=Path, default=None, help="Override logs/r12_qre_psro directory.")
    ap.add_argument("--r13-dir", type=Path, default=None, help="Override logs/r13_orthogonal directory.")
    ap.add_argument("--r14-dir", type=Path, default=None, help="R14 Gen 5 directory (default: auto logs/r14_gen5).")
    ap.add_argument("--r15-dir", type=Path, default=None, help="R15 Gen 6 directory (default: auto logs/r15_gen6).")
    ap.add_argument("--r16-dir", type=Path, default=None, help="R16 Gen 7 directory (default: auto logs/r16_gen7).")
    ap.add_argument("--r17-dir", type=Path, default=None, help="Optional R17 Gen 8 directory (e.g. logs/r17_gen8).")
    ap.add_argument("--r18-dir", type=Path, default=None, help="Optional R18 Gen 9 directory (e.g. logs/r18_gen9).")
    ap.add_argument("--portfolio-dir", type=Path, default=None, help="Override directory for portfolio matrix chart.")
    ap.add_argument(
        "--models",
        type=str,
        default=None,
        help="Optional comma-separated model roster override for multimap_v4_heatmap.png.",
    )
    ap.add_argument("--out-dir", type=Path, default=None, help="Output PNG directory (default: docs/charts).")
    ap.add_argument("--scale", type=int, default=2, help="Supersampling scale factor (1 or 2, default: 2).")
    ap.add_argument(
        "--charts",
        type=str,
        default="all",
        help="Comma-separated subset of: exploitability,heatmap,portfolio,summary_cards (or 'all').",
    )
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    root = args.repo_root.resolve()
    r8_dir = (args.r8_dir or (root / "logs" / "v5_nash_psro_r8")).resolve()
    r11_dir = (args.r11_dir or (root / "logs" / "r11_qre_psro")).resolve()
    r12_dir = (args.r12_dir or (root / "logs" / "r12_qre_psro")).resolve()
    r13_dir = (args.r13_dir or (root / "logs" / "r13_orthogonal")).resolve()

    # Auto-discover committed R14-R16; R17/R18 are loaded only when explicitly passed via --r17-dir/--r18-dir
    r14_dir = _resolve_optional_dir(args.r14_dir, root / "logs" / "r14_gen5", auto_discover=True)
    r15_dir = _resolve_optional_dir(args.r15_dir, root / "logs" / "r15_gen6", auto_discover=True)
    r16_dir = _resolve_optional_dir(args.r16_dir, root / "logs" / "r16_gen7", auto_discover=True)
    r17_dir = _resolve_optional_dir(args.r17_dir, root / "logs" / "r17_gen8", auto_discover=False)
    r18_dir = _resolve_optional_dir(args.r18_dir, root / "logs" / "r18_gen9", auto_discover=False)
    portfolio_dir = args.portfolio_dir.resolve() if args.portfolio_dir is not None else None
    out_dir = (args.out_dir or (root / "docs" / "charts")).resolve()

    custom_models = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else None
    charts = None if args.charts.strip().lower() == "all" else [c.strip() for c in args.charts.split(",") if c.strip()]

    results = generate_all_charts(
        r8_dir=r8_dir,
        r11_dir=r11_dir,
        r12_dir=r12_dir,
        r13_dir=r13_dir,
        out_dir=out_dir,
        r14_dir=r14_dir,
        r15_dir=r15_dir,
        r16_dir=r16_dir,
        r17_dir=r17_dir,
        r18_dir=r18_dir,
        portfolio_dir=portfolio_dir,
        custom_models=custom_models,
        scale=args.scale,
        charts=charts,
    )
    for key, (path, (w, h)) in results.items():
        size_kb = path.stat().st_size / 1024.0
        print(f"[OK] {key:16s} -> {path} ({w}x{h}, {size_kb:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
