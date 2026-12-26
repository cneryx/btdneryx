#!/usr/bin/env python3
"""Publication-grade CPU-only Progression & Portfolio Visualization Dashboard.

Parses real committed R8-R13 (and optional R14) JSON logs and renders four
supersampled anti-aliased PNG charts into ``docs/charts/`` using only Pillow
and NumPy (zero GPU usage, zero matplotlib dependency).

Generated charts:
  1. exploitability_trajectory.png
  2. ood9_map_heatmap.png
  3. r13_portfolio_matrix.png
  4. late_game_and_dfaref_progress.png
"""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont


# ---------------------------------------------------------------------------
# Color Palette & Colormaps (Colorblind-Safe Editorial Scientific Theme)
# ---------------------------------------------------------------------------

BG_OUTER = (248, 250, 252)       # #F8FAFC
BG_PANEL = (255, 255, 255)       # #FFFFFF
BORDER_SUBTLE = (226, 232, 240)  # #E2E8F0
BORDER_STRONG = (148, 163, 184)  # #94A3B8
GRID_LINE = (241, 245, 249)      # #F1F5F9
GRID_MAJOR = (226, 232, 240)     # #E2E8F0

TEXT_PRIMARY = (15, 23, 42)      # #0F172A
TEXT_SECONDARY = (71, 85, 105)   # #475569
TEXT_MUTED = (100, 116, 139)     # #64748B

BLUE_DARK = (30, 64, 175)        # #1E40AF
BLUE_MAIN = (37, 99, 235)        # #2563EB
BLUE_SOFT = (96, 165, 250)       # #60A5FA
TEAL_MAIN = (13, 148, 136)       # #0D9488
EMERALD = (5, 150, 105)          # #059669
EMERALD_BG = (236, 253, 245)     # #ECFDF5
AMBER_MAIN = (217, 119, 6)       # #D97706
AMBER_SOFT = (254, 243, 199)     # #FEF3C7
GOLD_BORDER = (217, 119, 6)      # #D97706
CRIMSON = (220, 38, 38)          # #DC2626
ROSE_SOFT = (254, 242, 242)      # #FEF2F2
VIOLET = (124, 58, 237)          # #7C3AED
VIOLET_SOFT = (245, 243, 255)    # #F5F3FF
SLATE_CELL = (226, 232, 240)     # #E2E8F0
SLATE_DARK = (51, 65, 85)        # #334155

MODEL_PALETTE: List[Tuple[int, int, int]] = [
    (100, 116, 139),  # r11_g1_s2    - Slate
    (14, 116, 144),   # r12_s1       - Cyan-Teal
    (37, 99, 235),    # r12_s2       - Royal Blue
    (5, 150, 105),    # r13_s1_gen   - Emerald (Apex)
    (217, 119, 6),    # r13_s2_jugg  - Amber
    (124, 58, 237),   # r13_s3_tempo - Violet
    (225, 29, 72),    # r14_1        - Rose
    (2, 132, 199),    # r14_2        - Sky
    (101, 163, 13),   # r14_3        - Lime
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

OOD9_MAP_LABELS: Dict[str, str] = {
    "indoor_pools": "Indoor\nPools",
    "off_piste": "Off\nPiste",
    "zen_garden": "Zen\nGarden",
    "mountain_pass": "Mountain\nPass",
    "hydro_dam": "Hydro\nDam",
    "shipwreck": "Shipwreck",
    "yin_yang": "Yin\nYang",
    "battle_river": "Battle\nRiver",
    "bloon_circles": "Bloon\nCircles",
}

DEFAULT_COMPARE_MODELS: List[str] = [
    "r11_g1_s2",
    "r12_s1",
    "r12_s2",
    "r13_s1_gen",
    "r13_s2_jugg",
    "r13_s3_tempo",
]

MODEL_SHORT_TAGS: Dict[str, str] = {
    "r11_g1_s2": "R11 Main",
    "r12_s1": "R12 Main",
    "r12_s2": "R12 Apex",
    "r13_s1_gen": "R13 Gen",
    "r13_s2_jugg": "R13 Jugg",
    "r13_s3_tempo": "R13 Tempo",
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


def cmap_ood9(wr_pct: float) -> Tuple[int, int, int]:
    """Perceptually smooth Red -> Amber -> Pale Yellow -> Emerald ramp for 0-100% WR."""
    stops = [
        (0.0, (153, 27, 27)),     # #991B1B
        (25.0, (220, 38, 38)),    # #DC2626
        (50.0, (245, 158, 11)),   # #F59E0B
        (72.0, (254, 240, 138)),  # #FEF08A
        (86.0, (110, 231, 183)),  # #6EE7B7
        (95.0, (13, 148, 102)),   # #0D9466 (richer emerald for crisp white text)
        (100.0, (6, 95, 70)),     # #065F46
    ]
    return _interp_stops(wr_pct, stops)


def cmap_payoff_diverging(wr_pct: float) -> Tuple[int, int, int]:
    """Diverging Crimson (0%) -> Crisp White (50%) -> Deep Royal Blue (100%)."""
    stops = [
        (0.0, (185, 28, 28)),     # #B91C1C
        (20.0, (239, 68, 68)),    # #EF4444
        (38.0, (254, 202, 202)),  # #FECACA
        (50.0, (248, 250, 252)),  # #F8FAFC
        (62.0, (191, 219, 254)),  # #BFDBFE
        (80.0, (59, 130, 246)),   # #3B82F6
        (100.0, (29, 78, 216)),   # #1D4ED8
    ]
    return _interp_stops(wr_pct, stops)


def auto_text_color(rgb: Tuple[int, int, int]) -> Tuple[int, int, int]:
    """WCAG relative luminance selector for crisp cell text contrast."""
    def _lin(c: int) -> float:
        x = c / 255.0
        return x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4
    lum = 0.2126 * _lin(rgb[0]) + 0.7152 * _lin(rgb[1]) + 0.0722 * _lin(rgb[2])
    return (255, 255, 255) if lum < 0.42 else TEXT_PRIMARY


def blend_rgba(base: Tuple[int, int, int], overlay: Tuple[int, int, int], alpha: float) -> Tuple[int, int, int]:
    return (
        int(round(base[0] * (1.0 - alpha) + overlay[0] * alpha)),
        int(round(base[1] * (1.0 - alpha) + overlay[1] * alpha)),
        int(round(base[2] * (1.0 - alpha) + overlay[2] * alpha)),
    )


# ---------------------------------------------------------------------------
# Math Utilities (Exact Pure-NumPy Simplex Minimax LP & Wilson 95% CI)
# ---------------------------------------------------------------------------

def solve_deploy_minimax_lp(matrix: np.ndarray) -> Tuple[float, np.ndarray, float]:
    """Solve exact asymmetric minimax LP: min_{x in Delta} max_i (A x)_i.

    Args:
        matrix: (n_attackers, n_defenders) win-rate matrix in [0, 1].

    Returns:
        (minimax_attacker_wr, defender_weights, eff_support)
    """
    A = np.asarray(matrix, dtype=np.float64)
    if A.ndim != 2 or A.shape[0] == 0 or A.shape[1] == 0:
        raise ValueError(f"Expected non-empty 2D payoff matrix, got shape {A.shape}")
    m, n = A.shape
    if n == 1:
        x = np.array([1.0], dtype=np.float64)
        return float(np.max(A[:, 0])), x, 1.0

    # Shift strictly positive so y = x / (t + shift) has trivial feasible origin y=0:
    # max sum(y) s.t. (A + shift) y <= 1, y >= 0.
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
        col = int(neg[0])  # Bland's rule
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
# Data Structures & Real JSON Loaders
# ---------------------------------------------------------------------------

@dataclass
class MilestonePoint:
    label: str
    sublabel: str
    regime: str  # "single_map" or "multi_map"
    post_main_minimax_pct: float
    post_main_eff_support: float
    end_minimax_pct: float
    end_eff_support: float
    worst_exp_wr_pct: float
    other_exp_wr_pct: Optional[float] = None
    worst_exp_name: str = ""
    note: str = ""


@dataclass
class Ood9HeatmapData:
    models: List[str]
    maps: List[str]
    mean_matrix: np.ndarray       # (n_models, n_maps)
    gm_matrix: np.ndarray         # (n_models, n_maps)
    pf_matrix: np.ndarray         # (n_models, n_maps)
    pooled_scores: List[float]    # (n_models,)
    pooled_cis: List[Tuple[float, float]]
    includes_r14: bool = False


@dataclass
class R13PortfolioData:
    ordered_labels: List[str]
    roles: Dict[str, str]
    matrix: np.ndarray            # (15, 15) float WR% (NaN on diagonal)
    post_main_weights: Dict[str, float]
    post_main_minimax_pct: float
    post_main_eff_support: float
    end_weights: Dict[str, float]
    end_minimax_pct: float
    end_eff_support: float
    rps_edges: List[Tuple[str, str, float]]
    exp_self_vs_cross_pct: float
    exp_self_mix_pct: float
    exp_cross_mix_pct: float
    exp_self_vs_tempo_pct: float
    exp_cross_vs_r11g1s2_pct: float
    block_splits: Tuple[int, int]  # (n_mains, n_mains + n_r13_exps)


@dataclass
class BarPoint:
    score_pct: float
    ci_lo: float
    ci_hi: float


@dataclass
class LateGameDfaRefData:
    models: List[str]
    dfa_maps: List[str]
    dfa_scores: Dict[str, Dict[str, BarPoint]]     # map -> model -> BarPoint
    fork_opps: List[str]
    fork_scores: Dict[str, Dict[str, BarPoint]]    # opp -> model -> BarPoint
    suite_metrics: List[str]
    suite_scores: Dict[str, Dict[str, BarPoint]]   # metric -> model -> BarPoint
    includes_r14: bool = False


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


def _try_load_r14_milestone(r14_dir: Optional[Path]) -> Optional[MilestonePoint]:
    """Flexibly parse an R14 Gen 5 directory if present and complete."""
    if r14_dir is None or not r14_dir.exists():
        return None

    # Layout A: R13-style stage2_summary.json + stage3_summary.json
    s2_path = r14_dir / "stage2_summary.json"
    s3_path = r14_dir / "stage3_summary.json"
    if s2_path.exists() and s3_path.exists():
        s2 = _load_json(s2_path)
        s3 = _load_json(s3_path)
        pm = s2.get("deploy_minimax_post_main") or {}
        em = s3.get("deploy_minimax_end") or {}
        exps_dict = s3.get("exploiters") or {}
        exps: List[Tuple[str, float]] = []
        for name, info in exps_dict.items():
            wr = info.get("mixture_wr_pct")
            if wr is None and isinstance(info.get("mixture_eval"), dict):
                wr = info["mixture_eval"].get("mixture_wr_pct")
            if wr is not None:
                exps.append((name, float(wr)))
        if pm and em and exps:
            exps.sort(key=lambda t: t[1], reverse=True)
            return MilestonePoint(
                label="R14\n(Gen 5)",
                sublabel="Gen 5",
                regime="multi_map",
                post_main_minimax_pct=float(pm["minimax_attacker_wr_pct"]),
                post_main_eff_support=float(pm["eff_support"]),
                end_minimax_pct=float(em["minimax_attacker_wr_pct"]),
                end_eff_support=float(em["eff_support"]),
                worst_exp_wr_pct=exps[0][1],
                other_exp_wr_pct=exps[1][1] if len(exps) > 1 else None,
                worst_exp_name=exps[0][0],
            )

    # Layout B: run_nash_psro.py scorecard.json (top-level or psro/)
    for sc_rel in ("scorecard.json", "psro/scorecard.json"):
        sc_path = r14_dir / sc_rel
        if sc_path.exists():
            sc = _load_json(sc_path)
            gens = sc.get("generations") or []
            if not gens:
                continue
            g = gens[-1]
            pm = g.get("deploy_minimax_post_main")
            em = g.get("deploy_minimax_end")
            exps = _extract_exp_wrs_from_scorecard_gen(g)
            if pm and em and exps:
                exps.sort(key=lambda t: t[1], reverse=True)
                return MilestonePoint(
                    label="R14\n(Gen 5)",
                    sublabel="Gen 5",
                    regime="multi_map",
                    post_main_minimax_pct=float(pm["minimax_attacker_wr_pct"]),
                    post_main_eff_support=float(pm["eff_support"]),
                    end_minimax_pct=float(em["minimax_attacker_wr_pct"]),
                    end_eff_support=float(em["eff_support"]),
                    worst_exp_wr_pct=exps[0][1],
                    other_exp_wr_pct=exps[1][1] if len(exps) > 1 else None,
                    worst_exp_name=exps[0][0],
                )

    return None


def load_exploitability_trajectory(
    r8_dir: Path,
    r11_dir: Path,
    r12_dir: Path,
    r13_dir: Path,
    r14_dir: Optional[Path] = None,
) -> List[MilestonePoint]:
    """Parse real committed R8 -> R9 -> R11 -> R12 -> R13 (+ optional R14) trajectory."""
    points: List[MilestonePoint] = []

    # --- R8 (Gen 2) & R9 (Gen 4) from logs/v5_nash_psro_r8 ---
    r8_sc = _load_json(r8_dir / "scorecard.json")
    r8_gens = {int(g["generation"]): g for g in r8_sc["generations"]}

    for gen_idx, label, sublabel in [
        (2, "R8\n(Gen 2)", "Offside-only"),
        (4, "R9\n(Gen 4)", "Offside-only"),
    ]:
        g = r8_gens[gen_idx]
        pm_wr, pm_eff, _ = _compute_deploy_minimax_from_payoff(
            r8_dir / f"payoff_gen{gen_idx}_post_main.json"
        )
        em_wr, em_eff, _ = _compute_deploy_minimax_from_payoff(
            r8_dir / f"payoff_gen{gen_idx}_end.json"
        )
        exps = sorted(_extract_exp_wrs_from_scorecard_gen(g), key=lambda t: t[1], reverse=True)
        points.append(
            MilestonePoint(
                label=label,
                sublabel=sublabel,
                regime="single_map",
                post_main_minimax_pct=pm_wr,
                post_main_eff_support=pm_eff,
                end_minimax_pct=em_wr,
                end_eff_support=em_eff,
                worst_exp_wr_pct=exps[0][1],
                other_exp_wr_pct=exps[1][1] if len(exps) > 1 else None,
                worst_exp_name=exps[0][0],
            )
        )

    # --- R11 (Gen 2) from logs/r11_qre_psro ---
    r11_sc = _load_json(r11_dir / "scorecard.json")
    r11_g2 = [g for g in r11_sc["generations"] if int(g["generation"]) == 2][0]
    r11_pm_wr, r11_pm_eff, _ = _compute_deploy_minimax_from_payoff(
        r11_dir / "payoff_gen2_post_main_neural.json"
    )
    r11_em_wr, r11_em_eff, _ = _compute_deploy_minimax_from_payoff(
        r11_dir / "payoff_gen2_end.json"
    )
    r11_exps = sorted(_extract_exp_wrs_from_scorecard_gen(r11_g2), key=lambda t: t[1], reverse=True)
    points.append(
        MilestonePoint(
            label="R11\n(Gen 2)",
            sublabel="M=24 QRE",
            regime="multi_map",
            post_main_minimax_pct=r11_pm_wr,
            post_main_eff_support=r11_pm_eff,
            end_minimax_pct=r11_em_wr,
            end_eff_support=r11_em_eff,
            worst_exp_wr_pct=r11_exps[0][1],
            other_exp_wr_pct=r11_exps[1][1] if len(r11_exps) > 1 else None,
            worst_exp_name=r11_exps[0][0],
        )
    )

    # --- R12 (Gen 3) from logs/r12_qre_psro/psro/scorecard.json ---
    r12_sc = _load_json(r12_dir / "psro" / "scorecard.json")
    r12_g1 = r12_sc["generations"][0]
    r12_pm = r12_g1["deploy_minimax_post_main"]
    r12_em = r12_g1["deploy_minimax_end"]
    r12_exps = sorted(_extract_exp_wrs_from_scorecard_gen(r12_g1), key=lambda t: t[1], reverse=True)
    points.append(
        MilestonePoint(
            label="R12\n(Gen 3)",
            sublabel="M=30 QRE",
            regime="multi_map",
            post_main_minimax_pct=float(r12_pm["minimax_attacker_wr_pct"]),
            post_main_eff_support=float(r12_pm["eff_support"]),
            end_minimax_pct=float(r12_em["minimax_attacker_wr_pct"]),
            end_eff_support=float(r12_em["eff_support"]),
            worst_exp_wr_pct=r12_exps[0][1],
            other_exp_wr_pct=r12_exps[1][1] if len(r12_exps) > 1 else None,
            worst_exp_name=r12_exps[0][0],
        )
    )

    # --- R13 (Gen 4) from logs/r13_orthogonal ---
    r13_s2 = _load_json(r13_dir / "stage2_summary.json")
    r13_s3 = _load_json(r13_dir / "stage3_summary.json")
    r13_pm = r13_s2["deploy_minimax_post_main"]
    r13_em = r13_s3["deploy_minimax_end"]
    r13_exps = sorted(
        [(name, float(v["mixture_wr_pct"])) for name, v in r13_s3["exploiters"].items()],
        key=lambda t: t[1],
        reverse=True,
    )
    points.append(
        MilestonePoint(
            label="R13\n(Gen 4)",
            sublabel="3-Main Ortho",
            regime="multi_map",
            post_main_minimax_pct=float(r13_pm["minimax_attacker_wr_pct"]),
            post_main_eff_support=float(r13_pm["eff_support"]),
            end_minimax_pct=float(r13_em["minimax_attacker_wr_pct"]),
            end_eff_support=float(r13_em["eff_support"]),
            worst_exp_wr_pct=r13_exps[0][1],
            other_exp_wr_pct=r13_exps[1][1] if len(r13_exps) > 1 else None,
            worst_exp_name=r13_exps[0][0],
            note="Exact Nash Post-Main; -20.1pp End drop",
        )
    )

    # --- Optional R14 (Gen 5) ---
    r14_pt = _try_load_r14_milestone(r14_dir)
    if r14_pt is not None:
        points.append(r14_pt)

    return points


def _discover_r14_audit_mains(r14_dir: Optional[Path], existing: Sequence[str]) -> Tuple[List[str], Dict[str, Any]]:
    if r14_dir is None or not r14_dir.exists():
        return [], {}
    audit_path = r14_dir / "audit" / "audit_summary.json"
    if not audit_path.exists():
        audit_path = r14_dir / "audit_summary.json"
    if not audit_path.exists():
        return [], {}
    data = _load_json(audit_path)
    models_dict = data.get("models") or {}
    new_mains: List[str] = []
    for name in models_dict.keys():
        if name in existing:
            continue
        if name.startswith("exp_") or "exp_" in name:
            continue
        new_mains.append(name)
    return new_mains, models_dict


def load_ood9_heatmap_data(
    r13_dir: Path,
    r12_dir: Optional[Path] = None,
    r11_dir: Optional[Path] = None,
    r14_dir: Optional[Path] = None,
) -> Ood9HeatmapData:
    """Load Model x Map OOD9 win rates (GM, PF, and mean) from audit JSONs."""
    r13_audit = _load_json(r13_dir / "audit" / "audit_summary.json")["models"]
    fallback_audits: List[Dict[str, Any]] = []
    for d in (r12_dir, r11_dir):
        if d is not None and (d / "audit" / "audit_summary.json").exists():
            fallback_audits.append(_load_json(d / "audit" / "audit_summary.json")["models"])

    # Alias map for cross-generation model names in older audits
    alias_map = {
        "r11_g1_s2": ["r11_g1_s2", "r11_v5_psro_g1_s2", "v5_psro_g1_s2"],
        "r12_s1": ["r12_s1", "v5_psro_g1_s1"],
        "r12_s2": ["r12_s2", "v5_psro_g1_s2"],
    }

    def _lookup(name: str, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if extra and name in extra:
            return extra[name]
        if name in r13_audit:
            return r13_audit[name]
        for fb in fallback_audits:
            for cand in alias_map.get(name, [name]):
                if cand in fb:
                    return fb[cand]
        raise KeyError(f"Model {name!r} not found in audit summaries")

    models = list(DEFAULT_COMPARE_MODELS)
    r14_mains, r14_models_dict = _discover_r14_audit_mains(r14_dir, models)
    models.extend(r14_mains)

    n_m, n_maps = len(models), len(OOD9_MAPS)
    mean_mat = np.zeros((n_m, n_maps), dtype=np.float64)
    gm_mat = np.zeros((n_m, n_maps), dtype=np.float64)
    pf_mat = np.zeros((n_m, n_maps), dtype=np.float64)
    pooled_scores: List[float] = []
    pooled_cis: List[Tuple[float, float]] = []

    for i, mname in enumerate(models):
        entry = _lookup(mname, r14_models_dict)
        ood9 = entry["ood9"]
        pooled_scores.append(float(ood9["combined_ood9_pct"]))
        ci = ood9.get("combined_ci95") or [pooled_scores[-1], pooled_scores[-1]]
        pooled_cis.append((float(ci[0]), float(ci[1])))
        per_map = ood9["per_map"]
        for j, mp in enumerate(OOD9_MAPS):
            gm = float(per_map[mp]["gm_score"])
            pf = float(per_map[mp]["pf_score"])
            gm_mat[i, j] = gm
            pf_mat[i, j] = pf
            mean_mat[i, j] = 0.5 * (gm + pf)

    return Ood9HeatmapData(
        models=models,
        maps=list(OOD9_MAPS),
        mean_matrix=mean_mat,
        gm_matrix=gm_mat,
        pf_matrix=pf_mat,
        pooled_scores=pooled_scores,
        pooled_cis=pooled_cis,
        includes_r14=bool(r14_mains),
    )


def load_r13_portfolio_data(r13_dir: Path) -> R13PortfolioData:
    """Load R13 Post-Main & End H2H matrix, RPS cycle, exploiters, and deploy_minimax weights."""
    pm_json = _load_json(r13_dir / "payoff_post_main_deploy_minimax.json")
    end_json = _load_json(r13_dir / "payoff_end_deploy_minimax.json")
    s2 = _load_json(r13_dir / "stage2_summary.json")
    s3 = _load_json(r13_dir / "stage3_summary.json")

    raw_labels = [c["meta"]["label"] for c in end_json["checkpoints"]]
    roles: Dict[str, str] = end_json["meta"]["roles"]
    M_dict = end_json["h2h"]["matrix"]

    # Deliberate structural ordering:
    # Block 1 (8 mains): RPS triangle first -> End-minimax defenders -> remaining mains
    # Block 2 (2 R13 exploiters): exp_r13_self, exp_r13_cross
    # Block 3 (5 prior exploiters): historical exploiters
    preferred_order = [
        # RPS triangle (Post-Main deploy_minimax support)
        "r13_s1_gen",
        "r13_s2_jugg",
        "r12_s1",
        # Other End deploy_minimax mains + prior mains
        "r13_s3_tempo",
        "r11_g1_s2",
        "r12_s2",
        "r11_g2_s2",
        "r11_g1_s1",
        # New R13 85.2M exploiters
        "exp_r13_self",
        "exp_r13_cross",
        # Prior pool exploiters
        "exp_r12_cross",
        "exp_r12_self",
        "exp_g2end_cross",
        "exp_g2end_self",
        "exp_r11_g2_self",
    ]
    ordered = [lbl for lbl in preferred_order if lbl in raw_labels]
    for lbl in raw_labels:
        if lbl not in ordered:
            ordered.append(lbl)

    n = len(ordered)
    mat = np.full((n, n), np.nan, dtype=np.float64)
    for i, a in enumerate(ordered):
        for j, b in enumerate(ordered):
            if i != j:
                mat[i, j] = float(M_dict[a][b]["wr_pct"])

    n_mains = sum(1 for lbl in ordered if roles.get(lbl) == "main")
    n_r13_exps = sum(1 for lbl in ordered if lbl in ("exp_r13_self", "exp_r13_cross"))

    pm_dm = s2["deploy_minimax_post_main"]
    end_dm = s3["deploy_minimax_end"]
    pm_weights = {k: float(v) for k, v in pm_json["h2h"]["nash"]["weights"].items() if float(v) > 1e-4}
    end_weights = {k: float(v) for k, v in end_json["h2h"]["nash"]["weights"].items() if float(v) > 1e-4}

    rps_edges = [
        ("r13_s1_gen", "r12_s1", float(M_dict["r13_s1_gen"]["r12_s1"]["wr_pct"])),
        ("r12_s1", "r13_s2_jugg", float(M_dict["r12_s1"]["r13_s2_jugg"]["wr_pct"])),
        ("r13_s2_jugg", "r13_s1_gen", float(M_dict["r13_s2_jugg"]["r13_s1_gen"]["wr_pct"])),
    ]

    return R13PortfolioData(
        ordered_labels=ordered,
        roles=roles,
        matrix=mat,
        post_main_weights=pm_weights,
        post_main_minimax_pct=float(pm_dm["minimax_attacker_wr_pct"]),
        post_main_eff_support=float(pm_dm["eff_support"]),
        end_weights=end_weights,
        end_minimax_pct=float(end_dm["minimax_attacker_wr_pct"]),
        end_eff_support=float(end_dm["eff_support"]),
        rps_edges=rps_edges,
        exp_self_vs_cross_pct=float(M_dict["exp_r13_self"]["exp_r13_cross"]["wr_pct"]),
        exp_self_mix_pct=float(s3["exploiters"]["exp_r13_self"]["mixture_wr_pct"]),
        exp_cross_mix_pct=float(s3["exploiters"]["exp_r13_cross"]["mixture_wr_pct"]),
        exp_self_vs_tempo_pct=float(M_dict["exp_r13_self"]["r13_s3_tempo"]["wr_pct"]),
        exp_cross_vs_r11g1s2_pct=float(M_dict["exp_r13_cross"]["r11_g1_s2"]["wr_pct"]),
        block_splits=(n_mains, n_mains + n_r13_exps),
    )


def load_late_game_and_dfaref_data(
    r13_dir: Path,
    r14_dir: Optional[Path] = None,
) -> LateGameDfaRefData:
    """Load 4-map DfaRef, R16-R28 forks, 3-HO V4, and 10-Bot Gauntlet with 95% CIs."""
    r13_audit = _load_json(r13_dir / "audit" / "audit_summary.json")["models"]
    models = list(DEFAULT_COMPARE_MODELS)
    r14_mains, r14_models_dict = _discover_r14_audit_mains(r14_dir, models)
    models.extend(r14_mains)

    dfa_maps = ["offside", "concrete_alley", "water_hazard", "battle_park"]
    fork_opps = ["c3_t256_fork25", "v5_randlock_anchor"]
    suite_metrics = ["3-HO V4 Mean", "10-Bot Gauntlet"]

    dfa_scores: Dict[str, Dict[str, BarPoint]] = {mp: {} for mp in dfa_maps}
    fork_scores: Dict[str, Dict[str, BarPoint]] = {op: {} for op in fork_opps}
    suite_scores: Dict[str, Dict[str, BarPoint]] = {sm: {} for sm in suite_metrics}

    for mname in models:
        entry = r14_models_dict[mname] if mname in r14_models_dict else r13_audit[mname]

        # 4-map 4-bug-fixed DfaRef (seat=P0)
        for mp in dfa_maps:
            d = entry["dfa_ref_p0"][mp]
            ci = d.get("ci95") or [d["score_pct"], d["score_pct"]]
            dfa_scores[mp][mname] = BarPoint(float(d["score_pct"]), float(ci[0]), float(ci[1]))

        # Held-out R16-R28 forks
        for op in fork_opps:
            fk = entry["forks_r16_28"][op]
            ci = fk.get("ci95") or [fk["score_pct"], fk["score_pct"]]
            fork_scores[op][mname] = BarPoint(float(fk["score_pct"]), float(ci[0]), float(ci[1]))

        # 3-HO V4 Mean (exact pooled Wilson 95% CI across the 3 strictly held-out V4 matches)
        v4s = entry["v4_suite"]
        ho3_matches = [x for x in v4s["matches"] if "baked" not in x["v4_label"].lower()]
        tot_w = sum(float(x["v5_wins"]) + 0.5 * float(x.get("draws", 0)) for x in ho3_matches)
        tot_n = sum(int(x["completed"]) for x in ho3_matches)
        ho3_lo, ho3_hi = wilson_ci_pct(tot_w, tot_n)
        suite_scores["3-HO V4 Mean"][mname] = BarPoint(float(v4s["ho3_mean_pct"]), ho3_lo, ho3_hi)

        # 10-Bot Gauntlet
        g10 = entry["gauntlet_10bot"]
        gci = g10.get("ci95") or [g10["macro_wr_pct"], g10["macro_wr_pct"]]
        suite_scores["10-Bot Gauntlet"][mname] = BarPoint(
            float(g10["macro_wr_pct"]), float(gci[0]), float(gci[1])
        )

    return LateGameDfaRefData(
        models=models,
        dfa_maps=dfa_maps,
        dfa_scores=dfa_scores,
        fork_opps=fork_opps,
        fork_scores=fork_scores,
        suite_metrics=suite_metrics,
        suite_scores=suite_scores,
        includes_r14=bool(r14_mains),
    )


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
        # Round caps at vertices for silky polyline joints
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
        outline: Tuple[int, ...] = (255, 255, 255),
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
            r = radius * 0.92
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
            # Re-stroke crisp white border around polygon
            for k in range(4):
                p0, p1 = poly[k], poly[(k + 1) % 4]
                self.draw.line([p0, p1], fill=outline, width=ow)
        elif shape == "hollow_circle":
            self.draw.ellipse(
                [self._s(x - radius), self._s(y - radius), self._s(x + radius), self._s(y + radius)],
                fill=(255, 255, 255),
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

    def error_bar(
        self,
        x: float,
        y_lo: float,
        y_hi: float,
        color: Tuple[int, ...] = SLATE_DARK,
        cap_half_w: float = 4.0,
        width: float = 1.5,
    ) -> None:
        self.line(x, y_lo, x, y_hi, color, width)
        self.line(x - cap_half_w, y_lo, x + cap_half_w, y_lo, color, width)
        self.line(x - cap_half_w, y_hi, x + cap_half_w, y_hi, color, width)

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
        # Adjust for font ascent offset bbox[0], bbox[1] so placement is geometrically exact
        self.draw.multiline_text(
            (sx - bbox[0], sy - bbox[1]),
            s,
            font=font,
            fill=color,
            spacing=sp,
            align=al,
        )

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
        size: float = 11.0,
        pad_x: float = 8.0,
        pad_y: float = 4.0,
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
            self.text(tx, y0 + height + 6, f"{tv:.0f}%", style="regular", size=10.5, color=TEXT_SECONDARY, ha="center", va="top")
        if title:
            self.text(x0, y0 - 6, title, style="semibold", size=11.0, color=TEXT_SECONDARY, ha="left", va="bottom")

    def save(self, out_path: Path) -> Tuple[int, int]:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        rgb = self.img.convert("RGB")
        if self.scale > 1:
            rgb = rgb.resize((self.width, self.height), Image.Resampling.LANCZOS)
        rgb.save(out_path, format="PNG", optimize=True)
        return rgb.size


# ---------------------------------------------------------------------------
# Chart 1: Exploitability Trajectory & Portfolio Effective Support
# ---------------------------------------------------------------------------

def render_exploitability_trajectory(
    points: Sequence[MilestonePoint],
    out_path: Path,
    scale: int = 2,
) -> Tuple[int, int]:
    """Render Chart 1: R8 -> R9 -> R11 -> R12 -> R13 (+ R14) exploitability & eff_support."""
    W, H = 1620, 980
    cv = Canvas2D(W, H, scale=scale)

    # Header
    last_label = points[-1].label.replace("\n", " ")
    cv.text(
        48, 28,
        f"PSRO Exploitability & Portfolio Diversity Trajectory (R8 -> {last_label})",
        style="bold", size=24, color=TEXT_PRIMARY,
    )
    cv.text(
        48, 62,
        "Asymmetric deploy_minimax (Post-Main & Post-Admission End) vs. Worst Fresh 85.2M Offside Exploiter WR% and Effective Support",
        style="regular", size=13.5, color=TEXT_SECONDARY,
    )

    # Legend bar (top right / inline below subtitle)
    leg_y = 96
    leg_items = [
        ("Worst Fresh 85.2M Exploiter WR%", CRIMSON, "diamond"),
        ("End deploy_minimax (Post-Admission)", AMBER_MAIN, "square"),
        ("Post-Main deploy_minimax (In-Pool)", BLUE_MAIN, "circle"),
        ("Other Fresh Exploiter (e.g. self/cross)", CRIMSON, "hollow_circle"),
    ]
    lx = 48.0
    for lbl, col, shp in leg_items:
        if shp != "hollow_circle":
            cv.line(lx, leg_y, lx + 24, leg_y, col, 2.8)
        cv.marker(lx + 12, leg_y, shp, 5.5, col, outline=(255, 255, 255), outline_width=1.6)
        cv.text(lx + 32, leg_y, lbl, style="semibold", size=11.5, color=TEXT_PRIMARY, ha="left", va="center")
        tw, _ = cv.text_size(lbl, style="semibold", size=11.5)
        lx += 32 + tw + 26

    # Panel geometry
    plot_x0, plot_x1 = 104.0, W - 174.0
    top_y0, top_y1 = 152.0, 588.0
    bot_y0, bot_y1 = 640.0, 868.0

    # Top panel background & frame
    cv.rect(plot_x0, top_y0, plot_x1, top_y1, fill=BG_PANEL, outline=BORDER_STRONG, width=1.2)
    cv.rect(plot_x0, bot_y0, plot_x1, bot_y1, fill=BG_PANEL, outline=BORDER_STRONG, width=1.2)

    n = len(points)
    pad_x = 95.0
    xs = [
        plot_x0 + pad_x + (plot_x1 - plot_x0 - 2 * pad_x) * (i / max(1, n - 1))
        for i in range(n)
    ]

    def y_top(wr: float) -> float:
        return top_y1 - ((wr - 40.0) / (107.0 - 40.0)) * (top_y1 - top_y0)

    max_eff = max(3.6, max(max(p.post_main_eff_support, p.end_eff_support) for p in points) + 0.55)
    eff_ceil = math.ceil(max_eff * 2.0) / 2.0

    def y_bot(eff: float) -> float:
        return bot_y1 - (eff / eff_ceil) * (bot_y1 - bot_y0)

    # Shaded pass zone (<= 65%) and near-pass band (65%-68%)
    cv.rect(plot_x0 + 1, y_top(65.0), plot_x1 - 1, top_y1 - 1, fill=(240, 253, 244))
    cv.rect(plot_x0 + 1, y_top(68.0), plot_x1 - 1, y_top(65.0), fill=(255, 251, 235))

    # Regime divider between R9 (single_map) and R11 (multi_map) with pills cleanly above top axis
    split_idx = next((i for i, p in enumerate(points) if p.regime == "multi_map"), None)
    if split_idx is not None and split_idx > 0:
        div_x = 0.5 * (xs[split_idx - 1] + xs[split_idx])
        cv.rect(plot_x0 + 1, top_y0 + 1, div_x, top_y1 - 1, fill=(248, 250, 252, 130))
        cv.rect(plot_x0 + 1, bot_y0 + 1, div_x, bot_y1 - 1, fill=(248, 250, 252, 130))
        cv.dashed_line(div_x, top_y0, div_x, top_y1, BORDER_STRONG, 1.5, dash=6, gap=5)
        cv.dashed_line(div_x, bot_y0, div_x, bot_y1, BORDER_STRONG, 1.5, dash=6, gap=5)
        cv.pill(
            0.5 * (plot_x0 + div_x), top_y0 - 16,
            "Single-Map Offside PSRO",
            bg=(241, 245, 249), fg=SLATE_DARK, border=BORDER_STRONG, size=10.5, ha="center", va="center",
        )
        cv.pill(
            0.5 * (div_x + plot_x1), top_y0 - 16,
            "Multi-Map QRE-PSRO (M=24 -> M=30 -> Orthogonal Portfolio)",
            bg=(239, 246, 255), fg=BLUE_DARK, border=BLUE_SOFT, size=10.5, ha="center", va="center",
        )

    # Top panel horizontal grid & Y ticks
    for yv in (45, 50, 60, 70, 80, 90, 100):
        yy = y_top(yv)
        col = BORDER_STRONG if yv == 50 else GRID_MAJOR
        if yv == 50:
            cv.dashed_line(plot_x0, yy, plot_x1, yy, (148, 163, 184), 1.3, dash=4, gap=4)
        else:
            cv.line(plot_x0, yy, plot_x1, yy, col, 1.0)
        cv.text(plot_x0 - 10, yy, f"{yv}%", style="semibold" if yv == 50 else "regular", size=11.5, color=TEXT_SECONDARY, ha="right", va="center")

    # Right-side 50% Exact Nash label
    cv.text(plot_x1 + 10, y_top(50.0), "50% Exact Nash", style="semibold", size=10.5, color=TEXT_MUTED, ha="left", va="center")

    # Release (68%) & Stretch (65%) Gate Lines
    y_rel = y_top(68.0)
    y_str = y_top(65.0)
    cv.dashed_line(plot_x0, y_rel, plot_x1, y_rel, AMBER_MAIN, 2.2, dash=9, gap=5)
    cv.dashed_line(plot_x0, y_str, plot_x1, y_str, EMERALD, 2.2, dash=9, gap=5)
    cv.pill(plot_x1 + 8, y_rel - 4, "Release Gate <=68%", bg=AMBER_SOFT, fg=(146, 64, 14), border=AMBER_MAIN, size=10.5, ha="left", va="center")
    cv.pill(plot_x1 + 8, y_str + 14, "Stretch Gate <=65%", bg=EMERALD_BG, fg=(6, 95, 70), border=EMERALD, size=10.5, ha="left", va="center")

    # Vertical guide lines at each milestone
    for x in xs:
        cv.line(x, top_y0, x, top_y1, GRID_LINE, 1.0)
        cv.line(x, bot_y0, x, bot_y1, GRID_LINE, 1.0)

    # Plot lines (Top Panel)
    pts_pm = [(xs[i], y_top(points[i].post_main_minimax_pct)) for i in range(n)]
    pts_end = [(xs[i], y_top(points[i].end_minimax_pct)) for i in range(n)]
    pts_exp = [(xs[i], y_top(points[i].worst_exp_wr_pct)) for i in range(n)]

    cv.polyline(pts_pm, BLUE_MAIN, 3.2)
    cv.polyline(pts_end, AMBER_MAIN, 3.2)
    cv.polyline(pts_exp, CRIMSON, 3.4)

    # Secondary exploiter hollow markers (e.g., exp_r13_self = 90.1%, exp_g4_cross = 74.2%)
    for i, p in enumerate(points):
        if p.other_exp_wr_pct is not None and p.other_exp_wr_pct >= 42.0:
            yo = y_top(p.other_exp_wr_pct)
            # subtle thin vertical connector to worst exploiter
            cv.dashed_line(xs[i], y_top(p.worst_exp_wr_pct), xs[i], yo, (248, 113, 113), 1.1, dash=3, gap=3)
            cv.marker(xs[i], yo, "hollow_circle", 5.2, CRIMSON)

    # Draw primary markers & clean non-overlapping value labels
    for i, p in enumerate(points):
        x = xs[i]
        yp, ye, yx = pts_pm[i][1], pts_end[i][1], pts_exp[i][1]
        cv.marker(x, yp, "circle", 7.0, BLUE_MAIN)
        cv.marker(x, ye, "square", 6.8, AMBER_MAIN)
        cv.marker(x, yx, "diamond", 7.4, CRIMSON)

        # Smart vertical offsets to prevent any text collisions
        # Worst exploiter label
        exp_dy = -17.0
        if p.worst_exp_wr_pct > 97.5:
            exp_dy = -16.0
        cv.text(x, yx + exp_dy, f"{p.worst_exp_wr_pct:.1f}%", style="bold", size=11.5, color=CRIMSON, ha="center", va="bottom")

        # End deploy_minimax label
        if abs(p.worst_exp_wr_pct - p.end_minimax_pct) < 5.0:
            # Place End label neatly to the left with generous clearance from the sloped line
            cv.text(x - 22, ye + 6, f"{p.end_minimax_pct:.1f}%", style="bold", size=11.5, color=AMBER_MAIN, ha="right", va="center")
        elif p.end_minimax_pct < 66.5:
            cv.text(x, ye + 14, f"{p.end_minimax_pct:.1f}%", style="bold", size=11.5, color=AMBER_MAIN, ha="center", va="top")
        else:
            cv.text(x, ye - 14, f"{p.end_minimax_pct:.1f}%", style="bold", size=11.5, color=AMBER_MAIN, ha="center", va="bottom")

        # Post-Main deploy_minimax label
        pm_dy = 14.0 if p.post_main_minimax_pct <= 52.0 else -14.0
        cv.text(x, yp + pm_dy, f"{p.post_main_minimax_pct:.1f}%", style="bold", size=11.5, color=BLUE_MAIN, ha="center", va="top" if pm_dy > 0 else "bottom")

    # Callout annotations for R13 breakthroughs
    r13_idx = next((i for i, p in enumerate(points) if "R13" in p.label), None)
    if r13_idx is not None and r13_idx > 0:
        r12_p, r13_p = points[r13_idx - 1], points[r13_idx]
        delta_end = r13_p.end_minimax_pct - r12_p.end_minimax_pct
        mid_x = 0.5 * (xs[r13_idx - 1] + xs[r13_idx])
        mid_y = 0.5 * (y_top(r12_p.end_minimax_pct) + y_top(r13_p.end_minimax_pct))
        cv.pill(
            mid_x + 4, mid_y + 18,
            f"{delta_end:+.1f} pp End drop",
            bg=AMBER_SOFT, fg=(146, 64, 14), border=AMBER_MAIN, size=10.5, ha="center", va="center",
        )
        if r13_p.other_exp_wr_pct is not None:
            cv.text(
                xs[r13_idx] - 13, y_top(r13_p.other_exp_wr_pct),
                f"exp_r13_self: {r13_p.other_exp_wr_pct:.1f}%",
                style="semibold", size=10.5, color=CRIMSON, ha="right", va="center",
            )
        cv.pill(
            xs[r13_idx], y_top(43.2),
            "Exact Nash (eff=2.97)",
            bg=(239, 246, 255), fg=BLUE_DARK, border=BLUE_MAIN, size=10.0, ha="center", va="center",
        )

    # Top panel Y-axis title
    cv.rotated_text(30, 0.5 * (top_y0 + top_y1), "Attacker Win Rate (%)", angle=90, style="bold", size=13.0, color=TEXT_PRIMARY)

    # --- Bottom Panel: Effective Support (eff_support) Grouped Bars ---
    eff_ticks = [round(v, 1) for v in np.arange(0.0, eff_ceil + 0.01, 1.0)]
    for ev in eff_ticks:
        yy = y_bot(ev)
        cv.line(plot_x0, yy, plot_x1, yy, GRID_MAJOR, 1.0)
        cv.text(plot_x0 - 10, yy, f"{ev:.1f}", style="regular", size=11.0, color=TEXT_SECONDARY, ha="right", va="center")

    # Target eff_support >= 2.3 gate line
    y_eff_gate = y_bot(2.3)
    cv.dashed_line(plot_x0, y_eff_gate, plot_x1, y_eff_gate, VIOLET, 2.0, dash=8, gap=5)
    cv.pill(plot_x1 + 8, y_eff_gate, "Target eff_supp >= 2.3", bg=VIOLET_SOFT, fg=VIOLET, border=VIOLET, size=10.5, ha="left", va="center")

    bar_w = min(44.0, (plot_x1 - plot_x0) / (n * 3.4))
    gap_b = 6.0
    for i, p in enumerate(points):
        x = xs[i]
        # Post-Main eff_support bar (left)
        x_pm0, x_pm1 = x - bar_w - gap_b / 2.0, x - gap_b / 2.0
        y_pm = y_bot(p.post_main_eff_support)
        cv.rounded_rect(x_pm0, y_pm, x_pm1, bot_y1, radius=4.0, fill=BLUE_MAIN)
        cv.text(0.5 * (x_pm0 + x_pm1), y_pm - 5, f"{p.post_main_eff_support:.2f}", style="bold", size=11.0, color=BLUE_DARK, ha="center", va="bottom")

        # End eff_support bar (right)
        x_em0, x_em1 = x + gap_b / 2.0, x + bar_w + gap_b / 2.0
        y_em = y_bot(p.end_eff_support)
        cv.rounded_rect(x_em0, y_em, x_em1, bot_y1, radius=4.0, fill=TEAL_MAIN)
        cv.text(0.5 * (x_em0 + x_em1), y_em - 5, f"{p.end_eff_support:.2f}", style="bold", size=11.0, color=(15, 118, 110), ha="center", va="bottom")

        # X-axis milestone labels
        cv.text(x, bot_y1 + 10, p.label, style="bold", size=12.0, color=TEXT_PRIMARY, ha="center", va="top")
        cv.text(x, bot_y1 + 44, p.sublabel, style="regular", size=10.5, color=TEXT_MUTED, ha="center", va="top")

    # Bottom panel mini-legend & Y title
    cv.rotated_text(30, 0.5 * (bot_y0 + bot_y1), "Effective Support", angle=90, style="bold", size=13.0, color=TEXT_PRIMARY)
    cv.text(plot_x0 + 12, bot_y0 - 22, "Portfolio Diversity: deploy_minimax Effective Support (1 / sum w_i^2)", style="bold", size=12.5, color=TEXT_PRIMARY)
    # Mini bar legend on right of bottom header
    bx = plot_x1 - 330
    cv.rounded_rect(bx, bot_y0 - 21, bx + 14, bot_y0 - 9, radius=2.5, fill=BLUE_MAIN)
    cv.text(bx + 20, bot_y0 - 15, "Post-Main eff_supp", style="semibold", size=10.5, color=TEXT_SECONDARY, ha="left", va="center")
    cv.rounded_rect(bx + 165, bot_y0 - 21, bx + 179, bot_y0 - 9, radius=2.5, fill=TEAL_MAIN)
    cv.text(bx + 185, bot_y0 - 15, "End eff_supp", style="semibold", size=10.5, color=TEXT_SECONDARY, ha="left", va="center")

    # Footer
    cv.text(
        48, H - 22,
        "Sources: logs/v5_nash_psro_r8/scorecard.json, logs/r11_qre_psro/scorecard.json, logs/r12_qre_psro/psro/scorecard.json, logs/r13_orthogonal/stage{2,3}_summary.json (400 mirrored Offside games/pair; exact simplex LP).",
        style="regular", size=10.0, color=TEXT_MUTED, va="bottom",
    )

    return cv.save(out_path)


# ---------------------------------------------------------------------------
# Chart 2: Model x Map OOD9 Win-Rate Heatmap
# ---------------------------------------------------------------------------

def render_ood9_heatmap(
    data: Ood9HeatmapData,
    out_path: Path,
    scale: int = 2,
) -> Tuple[int, int]:
    """Render Chart 2: Model x Map strictly held-out Part A4 OOD9 heatmap."""
    n_models = len(data.models)
    n_maps = len(data.maps)
    cell_w = 114.0
    cell_h = 68.0
    summary_gap = 22.0
    summary_w = 128.0

    left_margin = 232.0
    right_margin = 52.0
    top_margin = 166.0
    bottom_margin = 126.0

    W = int(round(left_margin + n_maps * cell_w + summary_gap + summary_w + right_margin))
    H = int(round(top_margin + n_models * cell_h + bottom_margin))
    cv = Canvas2D(W, H, scale=scale)

    # Header
    title_suffix = " (+ R14 Gen 5)" if data.includes_r14 else " (R11 -> R13)"
    cv.text(
        48, 26,
        f"Zero-Leakage Part A4 OOD9 Win-Rate Heatmap{title_suffix}",
        style="bold", size=23, color=TEXT_PRIMARY,
    )
    cv.text(
        48, 59,
        "900 games/model (50g Grandmaster + 50g ProFarm per map across 9 strictly held-out maps). Top value: GM/PF mean WR%; bottom: GM% / PF%.",
        style="regular", size=13.0, color=TEXT_SECONDARY,
    )

    # Column headers (maps)
    for j, mp in enumerate(data.maps):
        cx = left_margin + (j + 0.5) * cell_w
        is_hard = mp in ("battle_river", "bloon_circles")
        cv.text(
            cx, top_margin - 14,
            OOD9_MAP_LABELS.get(mp, mp),
            style="bold" if is_hard else "semibold",
            size=12.0,
            color=CRIMSON if mp == "bloon_circles" else TEXT_PRIMARY,
            ha="center", va="bottom",
        )

    # Summary column header
    sum_x0 = left_margin + n_maps * cell_w + summary_gap
    cv.text(
        sum_x0 + summary_w / 2.0, top_margin - 14,
        "OOD9\nPooled (900g)",
        style="bold", size=12.0, color=BLUE_DARK, ha="center", va="bottom",
    )

    # Grid rows
    for i, mname in enumerate(data.models):
        y0 = top_margin + i * cell_h
        y1 = y0 + cell_h
        ym = 0.5 * (y0 + y1)

        # Row label & role badge
        is_r13_gen = mname == "r13_s1_gen"
        cv.text(
            left_margin - 16, ym - 9,
            mname,
            style="bold" if is_r13_gen else "semibold",
            size=13.5,
            color=EMERALD if is_r13_gen else TEXT_PRIMARY,
            ha="right", va="center",
        )
        tag = MODEL_SHORT_TAGS.get(mname, "R14 Main")
        cv.text(
            left_margin - 16, ym + 11,
            tag,
            style="regular", size=10.5, color=TEXT_MUTED, ha="right", va="center",
        )

        # Subtle group separator before R13 and before R14
        if i > 0 and ((mname == "r13_s1_gen") or (i == len(DEFAULT_COMPARE_MODELS))):
            cv.line(left_margin - 160, y0, sum_x0 + summary_w, y0, SLATE_DARK, 1.8)

        # Per-map cells
        for j in range(n_maps):
            x0 = left_margin + j * cell_w
            x1 = x0 + cell_w
            mean_v = float(data.mean_matrix[i, j])
            gm_v = float(data.gm_matrix[i, j])
            pf_v = float(data.pf_matrix[i, j])
            bg = cmap_ood9(mean_v)
            fg = auto_text_color(bg)
            cv.rect(x0 + 1.5, y0 + 1.5, x1 - 1.5, y1 - 1.5, fill=bg, outline=(255, 255, 255), width=1.5)
            cv.text(0.5 * (x0 + x1), ym - 9, f"{mean_v:.1f}%", style="bold", size=14.0, color=fg, ha="center", va="center")
            sub_fg = (241, 245, 249) if fg == (255, 255, 255) else TEXT_SECONDARY
            cv.text(0.5 * (x0 + x1), ym + 12, f"{gm_v:.0f} / {pf_v:.0f}", style="regular", size=10.5, color=sub_fg, ha="center", va="center")

        # Highlight r13_s1_gen bloon_circles breakthrough cell
        if mname == "r13_s1_gen" and "bloon_circles" in data.maps:
            bj = data.maps.index("bloon_circles")
            bx0 = left_margin + bj * cell_w + 2.0
            bx1 = left_margin + (bj + 1) * cell_w - 2.0
            cv.rect(bx0, y0 + 2.0, bx1, y1 - 2.0, outline=(254, 240, 138), width=3.0)

        # Pooled summary column cell
        pv = data.pooled_scores[i]
        ci_lo, ci_hi = data.pooled_cis[i]
        sbg = cmap_ood9(pv)
        sfg = auto_text_color(sbg)
        cv.rect(sum_x0 + 1.5, y0 + 1.5, sum_x0 + summary_w - 1.5, y1 - 1.5, fill=sbg, outline=SLATE_DARK if is_r13_gen else (255, 255, 255), width=2.2 if is_r13_gen else 1.5)
        cv.text(sum_x0 + summary_w / 2.0, ym - 9, f"{pv:.2f}%", style="bold", size=14.5, color=sfg, ha="center", va="center")
        sub_sfg = (241, 245, 249) if sfg == (255, 255, 255) else TEXT_SECONDARY
        cv.text(sum_x0 + summary_w / 2.0, ym + 12, f"[{ci_lo:.1f}, {ci_hi:.1f}]", style="regular", size=10.0, color=sub_sfg, ha="center", va="center")

    # Outer border around main heatmap and summary column
    grid_y1 = top_margin + n_models * cell_h
    cv.rect(left_margin, top_margin, left_margin + n_maps * cell_w, grid_y1, outline=BORDER_STRONG, width=1.4)
    cv.rect(sum_x0, top_margin, sum_x0 + summary_w, grid_y1, outline=BORDER_STRONG, width=1.4)

    # Bottom colorbar + key takeaway badges
    cb_y = grid_y1 + 34
    cv.colorbar_horizontal(left_margin, cb_y, 340.0, 16.0, cmap_ood9, ticks=(0, 25, 50, 75, 100), title="Win Rate (%)")

    # Callout pill on bottom right
    if "r13_s1_gen" in data.models and "r12_s2" in data.models and "bloon_circles" in data.maps:
        i13 = data.models.index("r13_s1_gen")
        i12 = data.models.index("r12_s2")
        jbc = data.maps.index("bloon_circles")
        bc_delta = data.mean_matrix[i13, jbc] - data.mean_matrix[i12, jbc]
        non_bc_r13 = float(np.mean(data.mean_matrix[i13, :jbc]))
        note_x = left_margin + 380.0
        cv.rounded_rect(note_x, cb_y - 16, sum_x0 + summary_w, cb_y + 38, radius=8.0, fill=BG_PANEL, outline=BORDER_STRONG, width=1.2)
        cv.text(
            note_x + 14, cb_y - 6,
            f"OOD9 Highlights: r13_s1_gen lifted bloon_circles {bc_delta:+.1f} pp vs r12_s2 ({data.mean_matrix[i12, jbc]:.1f}% -> {data.mean_matrix[i13, jbc]:.1f}%) "
            f"while averaging {non_bc_r13:.1f}% across the 8 non-circular maps.",
            style="semibold", size=11.0, color=TEXT_PRIMARY,
        )
        cv.text(
            note_x + 14, cb_y + 14,
            "r13_s3_tempo (90% Offside) reached 83.00% OOD9 (98/98 hydro_dam); bloon_circles remains the primary map-geometry bottleneck (target >=40%).",
            style="regular", size=10.5, color=TEXT_SECONDARY,
        )

    cv.text(
        48, H - 18,
        "Source: logs/r13_orthogonal/audit/audit_summary.json (0% overlap with M=30 training pools; 95% Wilson CIs in Pooled column).",
        style="regular", size=10.0, color=TEXT_MUTED, va="bottom",
    )

    return cv.save(out_path)


# ---------------------------------------------------------------------------
# Chart 3: R13 Annotated H2H Payoff Matrix, RPS Triangle & deploy_minimax
# ---------------------------------------------------------------------------

def render_r13_portfolio_matrix(
    data: R13PortfolioData,
    out_path: Path,
    scale: int = 2,
) -> Tuple[int, int]:
    """Render Chart 3: R13 15x15 H2H payoff matrix, RPS cycle, exploiters & deploy_minimax weights."""
    n = len(data.ordered_labels)
    cell_w = 54.0
    cell_h = 44.0
    mat_x0 = 178.0
    mat_y0 = 216.0
    mat_w = n * cell_w
    mat_h = n * cell_h

    right_x0 = mat_x0 + mat_w + 46.0
    right_w = 640.0
    W = int(round(right_x0 + right_w + 40.0))
    H = int(round(mat_y0 + mat_h + 110.0))
    cv = Canvas2D(W, H, scale=scale)

    # Header
    cv.text(
        42, 24,
        "R13 Orthogonal Portfolio: 15x15 Offside H2H Payoff Matrix & deploy_minimax Weights",
        style="bold", size=23, color=TEXT_PRIMARY,
    )
    cv.text(
        42, 57,
        "Row WR% vs. Column (400 mirrored Offside games/pair). Gold frame: Post-Main RPS triangle (50.00% exact Nash). Purple frame: fresh 85.2M R13 exploiters.",
        style="regular", size=13.0, color=TEXT_SECONDARY,
    )

    # Block headers above columns
    n_mains, n_end_r13exp = data.block_splits
    blocks = [
        (0, 3, "RPS Core", AMBER_SOFT, (146, 64, 14), AMBER_MAIN),
        (3, n_mains, "Other Mains", (239, 246, 255), BLUE_DARK, BLUE_SOFT),
        (n_mains, n_end_r13exp, "R13 Exps", VIOLET_SOFT, VIOLET, VIOLET),
        (n_end_r13exp, n, "Prior Exploiters", ROSE_SOFT, (153, 27, 27), (248, 113, 113)),
    ]
    for b0, b1, btitle, bbg, bfg, bbd in blocks:
        if b1 > b0:
            bx0 = mat_x0 + b0 * cell_w + 2
            bx1 = mat_x0 + b1 * cell_w - 2
            cv.rounded_rect(bx0, mat_y0 - 116, bx1, mat_y0 - 94, radius=5.0, fill=bbg, outline=bbd, width=1.1)
            cv.text(0.5 * (bx0 + bx1), mat_y0 - 105, btitle, style="bold", size=10.5, color=bfg, ha="center", va="center")

    # Column labels (rotated 45 deg for zero overlap)
    for j, lbl in enumerate(data.ordered_labels):
        cx = mat_x0 + (j + 0.5) * cell_w
        is_rps = j < 3
        is_r13e = n_mains <= j < n_end_r13exp
        col = (146, 64, 14) if is_rps else (VIOLET if is_r13e else TEXT_PRIMARY)
        cv.rotated_text(cx - 2, mat_y0 - 48, lbl, angle=42, style="bold" if (is_rps or is_r13e) else "semibold", size=10.5, color=col, anchor="center")

    # Draw matrix cells & row labels
    for i, rlbl in enumerate(data.ordered_labels):
        y0 = mat_y0 + i * cell_h
        y1 = y0 + cell_h
        ym = 0.5 * (y0 + y1)
        is_rps = i < 3
        is_r13e = n_mains <= i < n_end_r13exp
        lcol = (146, 64, 14) if is_rps else (VIOLET if is_r13e else TEXT_PRIMARY)
        cv.text(mat_x0 - 10, ym, rlbl, style="bold" if (is_rps or is_r13e) else "semibold", size=11.0, color=lcol, ha="right", va="center")

        for j in range(n):
            x0 = mat_x0 + j * cell_w
            x1 = x0 + cell_w
            v = data.matrix[i, j]
            if np.isnan(v):
                cv.rect(x0 + 0.8, y0 + 0.8, x1 - 0.8, y1 - 0.8, fill=SLATE_CELL, outline=(255, 255, 255), width=1.0)
                cv.text(0.5 * (x0 + x1), ym, "—", style="semibold", size=11.5, color=TEXT_MUTED, ha="center", va="center")
            else:
                bg = cmap_payoff_diverging(v)
                fg = auto_text_color(bg)
                cv.rect(x0 + 0.8, y0 + 0.8, x1 - 0.8, y1 - 0.8, fill=bg, outline=(255, 255, 255), width=1.0)
                txt = f"{v:.1f}" if (i < 3 and j < 3) or (n_mains <= i < n_end_r13exp and n_mains <= j < n_end_r13exp) else f"{v:.0f}"
                cv.text(0.5 * (x0 + x1), ym, txt, style="bold" if (i < 3 and j < 3) else "semibold", size=10.5, color=fg, ha="center", va="center")

    # Block dividers across matrix
    for split in (3, n_mains, n_end_r13exp):
        sx = mat_x0 + split * cell_w
        sy = mat_y0 + split * cell_h
        w = 2.4 if split in (n_mains, n_end_r13exp) else 1.5
        col = SLATE_DARK if split in (n_mains, n_end_r13exp) else BORDER_STRONG
        cv.line(sx, mat_y0, sx, mat_y0 + mat_h, col, w)
        cv.line(mat_x0, sy, mat_x0 + mat_w, sy, col, w)

    # Highlight Frames:
    # 1. Gold frame around 3x3 RPS Triangle
    cv.rect(mat_x0 + 1, mat_y0 + 1, mat_x0 + 3 * cell_w - 1, mat_y0 + 3 * cell_h - 1, outline=GOLD_BORDER, width=3.4)
    # 2. Purple frame around 2x2 R13 Exploiter H2H block (exp_r13_self vs exp_r13_cross = 84.5%)
    cv.rect(
        mat_x0 + n_mains * cell_w + 1,
        mat_y0 + n_mains * cell_h + 1,
        mat_x0 + n_end_r13exp * cell_w - 1,
        mat_y0 + n_end_r13exp * cell_h - 1,
        outline=VIOLET,
        width=3.2,
    )
    # Outer matrix border
    cv.rect(mat_x0, mat_y0, mat_x0 + mat_w, mat_y0 + mat_h, outline=SLATE_DARK, width=1.6)

    # Colorbar beneath matrix
    cv.colorbar_horizontal(
        mat_x0, mat_y0 + mat_h + 32, 340.0, 15.0, cmap_payoff_diverging,
        ticks=(0, 25, 50, 75, 100), title="Row Win Rate vs. Column (%)",
    )

    # -----------------------------------------------------------------------
    # Right Column Top Panel: deploy_minimax Support Weights (Post-Main vs End)
    # -----------------------------------------------------------------------
    card1_y0, card1_y1 = 104.0, 456.0
    cv.rounded_rect(right_x0, card1_y0, right_x0 + right_w, card1_y1, radius=10.0, fill=BG_PANEL, outline=BORDER_STRONG, width=1.3)
    cv.text(right_x0 + 20, card1_y0 + 16, "deploy_minimax Support Weights (Post-Main vs. End)", style="bold", size=15.0, color=TEXT_PRIMARY)

    # Summary KPI pills
    cv.pill(
        right_x0 + 20, card1_y0 + 54,
        f"Post-Main: {data.post_main_minimax_pct:.2f}% Exact Nash | eff={data.post_main_eff_support:.3f}",
        bg=(239, 246, 255), fg=BLUE_DARK, border=BLUE_MAIN, size=11.0, ha="left", va="center",
    )
    cv.pill(
        right_x0 + 340, card1_y0 + 54,
        f"End: {data.end_minimax_pct:.2f}% (-20.1pp) | eff={data.end_eff_support:.3f}",
        bg=EMERALD_BG, fg=(6, 95, 70), border=TEAL_MAIN, size=11.0, ha="left", va="center",
    )

    # Union of active defenders across Post-Main & End
    active_defenders = ["r13_s1_gen", "r13_s2_jugg", "r12_s1", "r13_s3_tempo", "r11_g1_s2"]
    for k in list(data.post_main_weights.keys()) + list(data.end_weights.keys()):
        if k not in active_defenders:
            active_defenders.append(k)

    bx0 = right_x0 + 132.0
    bx1 = right_x0 + right_w - 64.0
    max_w_pct = 50.0
    bars_top = card1_y0 + 90.0
    bars_bot = card1_y1 - 36.0
    row_step = (bars_bot - bars_top) / max(1, len(active_defenders))

    # Gridlines for bar chart
    for pct in (0, 10, 20, 30, 40, 50):
        gx = bx0 + (pct / max_w_pct) * (bx1 - bx0)
        cv.line(gx, bars_top - 4, gx, bars_bot + 4, GRID_MAJOR, 1.0)
        cv.text(gx, bars_bot + 9, f"{pct}%", style="regular", size=10.0, color=TEXT_MUTED, ha="center", va="top")

    for idx, dname in enumerate(active_defenders):
        ry = bars_top + idx * row_step + 4.0
        pm_w = data.post_main_weights.get(dname, 0.0) * 100.0
        en_w = data.end_weights.get(dname, 0.0) * 100.0
        cv.text(bx0 - 10, ry + 14, dname, style="bold" if (pm_w > 0 or en_w > 0) else "regular", size=11.5, color=TEXT_PRIMARY, ha="right", va="center")

        # Post-Main bar (top)
        bh = 12.0
        if pm_w > 0.05:
            x_end = bx0 + min(1.0, pm_w / max_w_pct) * (bx1 - bx0)
            cv.rounded_rect(bx0, ry, x_end, ry + bh, radius=3.0, fill=BLUE_MAIN)
            cv.text(x_end + 6, ry + bh / 2.0, f"{pm_w:.1f}%", style="bold", size=10.5, color=BLUE_DARK, ha="left", va="center")
        else:
            cv.text(bx0 + 4, ry + bh / 2.0, "0.0%", style="regular", size=9.5, color=BORDER_STRONG, ha="left", va="center")

        # End bar (bottom)
        if en_w > 0.05:
            x_end = bx0 + min(1.0, en_w / max_w_pct) * (bx1 - bx0)
            cv.rounded_rect(bx0, ry + bh + 4, x_end, ry + 2 * bh + 4, radius=3.0, fill=TEAL_MAIN)
            cv.text(x_end + 6, ry + 1.5 * bh + 4, f"{en_w:.1f}%", style="bold", size=10.5, color=(15, 118, 110), ha="left", va="center")
        else:
            cv.text(bx0 + 4, ry + 1.5 * bh + 4, "0.0%", style="regular", size=9.5, color=BORDER_STRONG, ha="left", va="center")

    # -----------------------------------------------------------------------
    # Right Column Middle Panel: Orthogonal RPS Triangle Diagram
    # -----------------------------------------------------------------------
    card2_y0, card2_y1 = 472.0, 732.0
    cv.rounded_rect(right_x0, card2_y0, right_x0 + right_w, card2_y1, radius=10.0, fill=BG_PANEL, outline=GOLD_BORDER, width=1.6)
    cv.text(right_x0 + 20, card2_y0 + 14, "Orthogonal Rock-Paper-Scissors Cycle (Post-Main Exact Nash)", style="bold", size=14.5, color=(146, 64, 14))

    # Triangle node positions
    cx_tri = right_x0 + right_w * 0.50
    top_node = (cx_tri, card2_y0 + 78)            # r13_s1_gen
    bl_node = (right_x0 + 140, card2_y1 - 44)     # r13_s2_jugg
    br_node = (right_x0 + right_w - 140, card2_y1 - 44)  # r12_s1
    node_pos = {
        "r13_s1_gen": top_node,
        "r12_s1": br_node,
        "r13_s2_jugg": bl_node,
    }
    node_sub = {
        "r13_s1_gen": f"w={data.post_main_weights.get('r13_s1_gen', 0)*100:.1f}%",
        "r12_s1": f"w={data.post_main_weights.get('r12_s1', 0)*100:.1f}%",
        "r13_s2_jugg": f"w={data.post_main_weights.get('r13_s2_jugg', 0)*100:.1f}%",
    }

    # Directed RPS arrows with win-rate pills
    edge_offsets = {
        ("r13_s1_gen", "r12_s1"): (46.0, -6.0),
        ("r12_s1", "r13_s2_jugg"): (0.0, 18.0),
        ("r13_s2_jugg", "r13_s1_gen"): (-46.0, -6.0),
    }
    for src, dst, wr in data.rps_edges:
        x0, y0 = node_pos[src]
        x1, y1 = node_pos[dst]
        dx, dy = x1 - x0, y1 - y0
        dist = math.hypot(dx, dy)
        ux, uy = dx / dist, dy / dist
        # Trim arrow ends outside node boxes
        ax0, ay0 = x0 + ux * 58.0, y0 + uy * 26.0
        ax1, ay1 = x1 - ux * 58.0, y1 - uy * 26.0
        cv.arrow(ax0, ay0, ax1, ay1, BLUE_MAIN, width=2.8, head_len=12.0, head_half_w=6.0)
        ox, oy = edge_offsets.get((src, dst), (0.0, 0.0))
        cv.pill(
            0.5 * (ax0 + ax1) + ox, 0.5 * (ay0 + ay1) + oy,
            f"beats {wr:.1f}%",
            bg=(239, 246, 255), fg=BLUE_DARK, border=BLUE_MAIN, size=10.5, ha="center", va="center",
        )

    # Draw nodes
    node_colors = {
        "r13_s1_gen": (EMERALD_BG, (6, 95, 70), EMERALD),
        "r13_s2_jugg": (AMBER_SOFT, (146, 64, 14), AMBER_MAIN),
        "r12_s1": ((239, 246, 255), BLUE_DARK, BLUE_MAIN),
    }
    for nm, (nx, ny) in node_pos.items():
        nbg, nfg, nbd = node_colors[nm]
        cv.rounded_rect(nx - 66, ny - 23, nx + 66, ny + 23, radius=8.0, fill=nbg, outline=nbd, width=2.0)
        cv.text(nx, ny - 6, nm, style="bold", size=12.0, color=nfg, ha="center", va="center")
        cv.text(nx, ny + 11, node_sub[nm], style="semibold", size=10.0, color=TEXT_SECONDARY, ha="center", va="center")

    # -----------------------------------------------------------------------
    # Right Column Bottom Panel: Dual-Basin Fresh 85.2M Exploiters Summary
    # -----------------------------------------------------------------------
    card3_y0, card3_y1 = 748.0, mat_y0 + mat_h
    cv.rounded_rect(right_x0, card3_y0, right_x0 + right_w, card3_y1, radius=10.0, fill=BG_PANEL, outline=VIOLET, width=1.6)
    cv.text(right_x0 + 20, card3_y0 + 14, "Fresh 85.2M Dual-Basin Exploiters: Non-Transitivity Proof", style="bold", size=14.0, color=VIOLET)

    bullets = [
        f"Direct Exploiter H2H: exp_r13_self beats exp_r13_cross {data.exp_self_vs_cross_pct:.1f}% (337-2-61).",
        f"exp_r13_self ({data.exp_self_mix_pct:.1f}% vs mix) held to {data.exp_self_vs_tempo_pct:.1f}% by r13_s3_tempo & 74.8% by r13_s1_gen.",
        f"exp_r13_cross ({data.exp_cross_mix_pct:.1f}% vs mix) held to {data.exp_cross_vs_r11g1s2_pct:.1f}% by r11_g1_s2 (driving End minimax -20.1pp).",
    ]
    for k, line in enumerate(bullets):
        cv.marker(right_x0 + 24, card3_y0 + 48 + k * 24, "circle", 3.5, VIOLET, outline=VIOLET, outline_width=1.0)
        cv.text(right_x0 + 34, card3_y0 + 48 + k * 24, line, style="regular", size=11.0, color=TEXT_PRIMARY, ha="left", va="center")

    cv.text(
        42, H - 18,
        "Sources: logs/r13_orthogonal/payoff_post_main_deploy_minimax.json, payoff_end_deploy_minimax.json, stage2_summary.json, stage3_summary.json.",
        style="regular", size=10.0, color=TEXT_MUTED, va="bottom",
    )

    return cv.save(out_path)


# ---------------------------------------------------------------------------
# Chart 4: 4-Map DfaRef, Held-Out R16-R28 Forks, 3-HO V4 & 10-Bot Gauntlet
# ---------------------------------------------------------------------------

def _draw_grouped_bar_panel(
    cv: Canvas2D,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    title: str,
    subtitle: str,
    groups: Sequence[str],
    group_labels: Sequence[str],
    models: Sequence[str],
    scores_by_group: Dict[str, Dict[str, BarPoint]],
    y_min: float,
    y_max: float,
    y_ticks: Sequence[float],
    ref_line: Optional[Tuple[float, str, Tuple[int, int, int]]] = None,
    value_fmt: str = "{:.0f}",
    highlight_callouts: Optional[List[Tuple[int, int, str]]] = None,
) -> None:
    """Render a crisp grouped bar panel with 95% CI error bars."""
    cv.rounded_rect(x0, y0, x1, y1, radius=10.0, fill=BG_PANEL, outline=BORDER_STRONG, width=1.2)
    cv.text(x0 + 16, y0 + 12, title, style="bold", size=14.5, color=TEXT_PRIMARY)
    cv.text(x0 + 16, y0 + 32, subtitle, style="regular", size=11.0, color=TEXT_SECONDARY)

    px0, px1 = x0 + 62.0, x1 - 20.0
    py0, py1 = y0 + 58.0, y1 - 44.0
    cv.rect(px0, py0, px1, py1, fill=BG_PANEL, outline=BORDER_SUBTLE, width=1.0)

    def y_map(v: float) -> float:
        clamped = max(y_min, min(y_max, v))
        return py1 - ((clamped - y_min) / max(1e-9, y_max - y_min)) * (py1 - py0)

    # Horizontal gridlines & ticks
    for tv in y_ticks:
        yy = y_map(tv)
        cv.line(px0, yy, px1, yy, GRID_MAJOR, 1.0)
        cv.text(px0 - 8, yy, f"{tv:.0f}%", style="regular", size=10.5, color=TEXT_SECONDARY, ha="right", va="center")

    if ref_line is not None:
        rv, rlbl, rcol = ref_line
        ry = y_map(rv)
        cv.dashed_line(px0, ry, px1, ry, rcol, 1.6, dash=6, gap=4)

    n_g = len(groups)
    n_m = len(models)
    slot_w = (px1 - px0) / max(1, n_g)
    group_inner = slot_w * 0.80
    bar_gap = 4.0
    bar_w = max(8.0, (group_inner - bar_gap * (n_m - 1)) / max(1, n_m))

    for gi, (gkey, glbl) in enumerate(zip(groups, group_labels)):
        gx_center = px0 + (gi + 0.5) * slot_w
        if gi > 0:
            cv.line(px0 + gi * slot_w, py0, px0 + gi * slot_w, py1, GRID_LINE, 1.0)
        start_x = gx_center - (n_m * bar_w + (n_m - 1) * bar_gap) / 2.0

        for mi, mname in enumerate(models):
            bp = scores_by_group[gkey][mname]
            bx0 = start_x + mi * (bar_w + bar_gap)
            bx1 = bx0 + bar_w
            bcx = 0.5 * (bx0 + bx1)
            col = MODEL_PALETTE[mi % len(MODEL_PALETTE)]

            by = y_map(bp.score_pct)
            if py1 - by >= 1.5:
                cv.rounded_rect(bx0, by, bx1, py1, radius=min(3.5, bar_w / 3.0), fill=col)
            else:
                cv.rect(bx0, py1 - 2.0, bx1, py1, fill=col)

            # 95% CI Error bar
            ylo = y_map(bp.ci_lo)
            yhi = y_map(bp.ci_hi)
            cv.error_bar(bcx, yhi, ylo, color=TEXT_PRIMARY, cap_half_w=min(4.5, bar_w * 0.30), width=1.4)

            # Numeric label cleanly above upper CI whisker (with subtle white backing if crossing ref line)
            lbl_y = min(by, yhi) - 4.0
            lbl_y = max(py0 + 12.0, lbl_y)
            txt = value_fmt.format(bp.score_pct)
            st = "bold" if mname == "r13_s1_gen" else "semibold"
            fs = 9.5 if n_m >= 6 else 10.5
            tw, th = cv.text_size(txt, style=st, size=fs)
            cv.rect(bcx - tw / 2.0 - 2.0, lbl_y - th - 1.0, bcx + tw / 2.0 + 2.0, lbl_y + 1.0, fill=(255, 255, 255, 225))
            cv.text(
                bcx, lbl_y,
                txt,
                style=st,
                size=fs,
                color=col if bp.score_pct > y_min + 2 else TEXT_MUTED,
                ha="center", va="bottom",
            )

        cv.text(gx_center, py1 + 10, glbl, style="bold", size=11.5, color=TEXT_PRIMARY, ha="center", va="top")

    # Draw reference line label on top in a crisp pill in open whitespace
    if ref_line is not None:
        rv, rlbl, rcol = ref_line
        ry = y_map(rv)
        if n_g == 2:
            # Open corridor cleanly between the 2 bar groups (zero overlap with bars/labels!)
            cv.pill(0.5 * (px0 + px1), ry - 12, rlbl, bg=(255, 255, 255, 240), fg=rcol, border=rcol, size=9.2, pad_x=6, pad_y=2, ha="center", va="center")
        else:
            cv.pill(px1 - 6, ry - 11, rlbl, bg=(255, 255, 255, 240), fg=rcol, border=rcol, size=9.2, pad_x=6, pad_y=2, ha="right", va="center")

    # Optional callout pills
    if highlight_callouts:
        for gi, mi, text in highlight_callouts:
            if gi < n_g and mi < n_m:
                gx_center = px0 + (gi + 0.5) * slot_w
                start_x = gx_center - (n_m * bar_w + (n_m - 1) * bar_gap) / 2.0
                bcx = start_x + mi * (bar_w + bar_gap) + bar_w / 2.0
                bp = scores_by_group[groups[gi]][models[mi]]
                cy = max(py0 + 18, y_map(bp.ci_hi) - 31)
                cv.pill(bcx, cy, text, bg=EMERALD_BG, fg=(6, 95, 70), border=EMERALD, size=9.8, ha="center", va="center")


def render_late_game_and_dfaref(
    data: LateGameDfaRefData,
    out_path: Path,
    scale: int = 2,
) -> Tuple[int, int]:
    """Render Chart 4: 3-panel bar chart with 95% error bars."""
    W, H = 1760, 980
    cv = Canvas2D(W, H, scale=scale)

    title_suffix = " (R11 -> R14)" if data.includes_r14 else " (R11 -> R13)"
    cv.text(
        44, 24,
        f"4-Map DfaRef, Held-Out R16-R28 Late-Game Forks & Benchmark Suite Progression{title_suffix}",
        style="bold", size=23, color=TEXT_PRIMARY,
    )
    cv.text(
        44, 57,
        "Identical fresh 4-bug-fixed DfaRef (seat=P0), held-out R16-R28 fork archive (400g), 3-HO V4 suite (1,200g), and 10-Bot Gauntlet (2,000g) with 95% error bars.",
        style="regular", size=13.0, color=TEXT_SECONDARY,
    )

    # Shared model color legend
    leg_y = 94.0
    lx = 44.0
    for mi, mname in enumerate(data.models):
        col = MODEL_PALETTE[mi % len(MODEL_PALETTE)]
        tag = MODEL_SHORT_TAGS.get(mname, "R14")
        label = f"{mname} ({tag})"
        cv.rounded_rect(lx, leg_y - 7, lx + 16, leg_y + 7, radius=3.0, fill=col)
        cv.text(lx + 22, leg_y, label, style="bold" if mname == "r13_s1_gen" else "semibold", size=11.5, color=TEXT_PRIMARY, ha="left", va="center")
        tw, _ = cv.text_size(label, style="bold" if mname == "r13_s1_gen" else "semibold", size=11.5)
        lx += 22 + tw + 24

    # Panel A (Top Full Width): 4-Map 4-Bug-Fixed DfaRef
    dfa_labels = [
        "Offside (400g, In-Pool)",
        "concrete_alley (100g)",
        "water_hazard (100g)",
        "battle_park (100g, HELD-OUT)",
    ]
    callouts_a: List[Tuple[int, int, str]] = []
    if "r13_s1_gen" in data.models and "r12_s2" in data.models:
        i13 = data.models.index("r13_s1_gen")
        i12 = data.models.index("r12_s2")
        bp_delta = data.dfa_scores["battle_park"]["r13_s1_gen"].score_pct - data.dfa_scores["battle_park"]["r12_s2"].score_pct
        callouts_a.append((3, i13, f"{bp_delta:+.0f}pp vs r12_s2!"))

    _draw_grouped_bar_panel(
        cv,
        x0=44.0, y0=122.0, x1=W - 44.0, y1=516.0,
        title="A. 4-Map 4-Bug-Fixed DfaReferenceBot (mode=26, seat=P0, Wilson 95% CI)",
        subtitle="r13_s1_gen dominates all 4 maps (92%-100%) and triggers first organic Farm placement (77%-87% Farm% on non-Offside maps)",
        groups=data.dfa_maps,
        group_labels=dfa_labels,
        models=data.models,
        scores_by_group=data.dfa_scores,
        y_min=0.0, y_max=120.0,
        y_ticks=(0, 20, 40, 60, 80, 100),
        ref_line=(75.0, "Vetting Gate 75%", AMBER_MAIN),
        value_fmt="{:.0f}",
        highlight_callouts=callouts_a,
    )

    # Panel B (Bottom Left): Held-Out R16-R28 Forks
    mid_gap = 24.0
    mid_x = W / 2.0
    fork_labels = [
        "vs c3_t256_fork25 (V4, 400g)",
        "vs v5_randlock_anchor (V5, 400g)",
    ]
    _draw_grouped_bar_panel(
        cv,
        x0=44.0, y0=538.0, x1=mid_x - mid_gap / 2.0, y1=H - 42.0,
        title="B. Held-Out R16-R28 Late-Game Forks (Paired Boot 95% CI)",
        subtitle="r13_s1_gen sets all-time highs: 77.25% vs V4 (+9.25pp) & 47.75% vs RandLock (SMFC 9.4/g)",
        groups=data.fork_opps,
        group_labels=fork_labels,
        models=data.models,
        scores_by_group=data.fork_scores,
        y_min=0.0, y_max=96.0,
        y_ticks=(0, 20, 40, 50, 60, 80),
        ref_line=(50.0, "50% Parity", SLATE_DARK),
        value_fmt="{:.1f}",
    )

    # Panel C (Bottom Right): 3-HO V4 Mean + 10-Bot Gauntlet (Zoomed 75%-102%)
    suite_labels = [
        "3 Strictly Held-Out V4s (1,200g)",
        "10-Bot Gauntlet Macro (2,000g)",
    ]
    _draw_grouped_bar_panel(
        cv,
        x0=mid_x + mid_gap / 2.0, y0=538.0, x1=W - 44.0, y1=H - 42.0,
        title="C. 3-HO V4 Suite & 10-Bot Gauntlet (Zoomed 75%-100%, Wilson 95% CI)",
        subtitle="All-time highs: r13_s1_gen 96.75% 3-HO V4 | r13_s3_tempo 99.70% 10-Bot (baked_W 100% all)",
        groups=data.suite_metrics,
        group_labels=suite_labels,
        models=data.models,
        scores_by_group=data.suite_scores,
        y_min=75.0, y_max=103.5,
        y_ticks=(75, 80, 85, 90, 95, 100),
        ref_line=(95.0, "10-Bot Vetting Gate 95%", AMBER_MAIN),
        value_fmt="{:.1f}",
    )

    cv.text(
        44, H - 16,
        "Source: logs/r13_orthogonal/audit/audit_summary.json (all baselines freshly evaluated under identical 4-bug-fixed DfaRef & held-out archives; error bars = 95% CIs).",
        style="regular", size=10.0, color=TEXT_MUTED, va="bottom",
    )

    return cv.save(out_path)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def generate_all_charts(
    r8_dir: Path,
    r11_dir: Path,
    r12_dir: Path,
    r13_dir: Path,
    out_dir: Path,
    r14_dir: Optional[Path] = None,
    scale: int = 2,
    charts: Optional[Sequence[str]] = None,
) -> Dict[str, Tuple[Path, Tuple[int, int]]]:
    """Generate selected (or all 4) dashboard PNG charts and return paths + dimensions."""
    selected = set(charts) if charts else {"exploitability", "ood9", "r13_matrix", "late_game"}
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs: Dict[str, Tuple[Path, Tuple[int, int]]] = {}

    if "exploitability" in selected:
        pts = load_exploitability_trajectory(r8_dir, r11_dir, r12_dir, r13_dir, r14_dir=r14_dir)
        p = out_dir / "exploitability_trajectory.png"
        dims = render_exploitability_trajectory(pts, p, scale=scale)
        outputs["exploitability"] = (p, dims)

    if "ood9" in selected:
        ood = load_ood9_heatmap_data(r13_dir, r12_dir=r12_dir, r11_dir=r11_dir, r14_dir=r14_dir)
        p = out_dir / "ood9_map_heatmap.png"
        dims = render_ood9_heatmap(ood, p, scale=scale)
        outputs["ood9"] = (p, dims)

    if "r13_matrix" in selected:
        port = load_r13_portfolio_data(r13_dir)
        p = out_dir / "r13_portfolio_matrix.png"
        dims = render_r13_portfolio_matrix(port, p, scale=scale)
        outputs["r13_matrix"] = (p, dims)

    if "late_game" in selected:
        lg = load_late_game_and_dfaref_data(r13_dir, r14_dir=r14_dir)
        p = out_dir / "late_game_and_dfaref_progress.png"
        dims = render_late_game_and_dfaref(lg, p, scale=scale)
        outputs["late_game"] = (p, dims)

    return outputs


def build_arg_parser() -> argparse.ArgumentParser:
    default_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(
        description="Generate R8-R13 (+ optional R14) progression & portfolio visualization PNGs."
    )
    ap.add_argument("--repo-root", type=Path, default=default_root, help="Repository root path.")
    ap.add_argument("--r8-dir", type=Path, default=None, help="Override logs/v5_nash_psro_r8 directory.")
    ap.add_argument("--r11-dir", type=Path, default=None, help="Override logs/r11_qre_psro directory.")
    ap.add_argument("--r12-dir", type=Path, default=None, help="Override logs/r12_qre_psro directory.")
    ap.add_argument("--r13-dir", type=Path, default=None, help="Override logs/r13_orthogonal directory.")
    ap.add_argument(
        "--r14-dir",
        type=Path,
        default=None,
        help="Optional R14 Gen 5 log directory (e.g. logs/r14_gen5) to append once complete.",
    )
    ap.add_argument("--out-dir", type=Path, default=None, help="Output PNG directory (default: docs/charts).")
    ap.add_argument("--scale", type=int, default=2, help="Supersampling scale factor (1 or 2, default: 2).")
    ap.add_argument(
        "--charts",
        type=str,
        default="all",
        help="Comma-separated subset of: exploitability,ood9,r13_matrix,late_game (or 'all').",
    )
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    root = args.repo_root.resolve()
    r8_dir = (args.r8_dir or (root / "logs" / "v5_nash_psro_r8")).resolve()
    r11_dir = (args.r11_dir or (root / "logs" / "r11_qre_psro")).resolve()
    r12_dir = (args.r12_dir or (root / "logs" / "r12_qre_psro")).resolve()
    r13_dir = (args.r13_dir or (root / "logs" / "r13_orthogonal")).resolve()
    r14_dir = args.r14_dir.resolve() if args.r14_dir is not None else None
    out_dir = (args.out_dir or (root / "docs" / "charts")).resolve()

    charts = None if args.charts.strip().lower() == "all" else [c.strip() for c in args.charts.split(",") if c.strip()]
    results = generate_all_charts(
        r8_dir=r8_dir,
        r11_dir=r11_dir,
        r12_dir=r12_dir,
        r13_dir=r13_dir,
        out_dir=out_dir,
        r14_dir=r14_dir,
        scale=args.scale,
        charts=charts,
    )
    for key, (path, (w, h)) in results.items():
        size_kb = path.stat().st_size / 1024.0
        print(f"[OK] {key:14s} -> {path} ({w}x{h}, {size_kb:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
