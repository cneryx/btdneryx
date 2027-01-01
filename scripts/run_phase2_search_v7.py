"""
Phase-2 Search v7 Grand-Unification Training & Dual-Layer Certification Orchestrator
(`scripts/run_phase2_search_v7.py`).

Trains `checkpoints_phase2_v7/main_s19_search_v7.pt` (`450u`, `mode=35`, `max_ticks=42000`,
seed `220001`, 100% pure-R1 — NO fork archive, NO surgical weight resets!) warm-started from
`checkpoints_phase2_v6/main_s18_search_v6.pt` using all Search v7 upgrades (`1e32f59`):
  - Pure RL invariants: `--sim2real --shaping 0.0 --kl-anchor-coef 0.0 --wait1-only --disable-reserve`
    (NO `--forbid-subbrf-farm-p2`, NO `--reset-ace-p2-crater-lift`, NO `--reset-critic-farm-inc-res-only`!)
  - Full `pool_41` (ZERO pruning: all 35 from `checkpoints_phase2_v6/pool_35` + all 6 new `s18` checkpoints)
  - Regime-Scoped Zero-Pollution Sub-Simplex 3-Regime Locked PFSP (`--pfsp-regime-scoped`,
    `2` Offside + `3` Long-4 + `3` MM, `K_sim=8`, `switch_every=1`, `min_explore=20`,
    `min_floor=0.015`, `single_cap_off=0.20`, `single_cap_l4=0.28`, `single_cap_mm=0.22`,
    `OFF` active `18/41`, `L4` active `13/41` [0% Offside rushers!], `MM` active `13/41` [0% Offside rushers!])
  - Search v7 (`8` SP + `16` PFSP [`4` off, `6` l4, `6` mm], `max_per_map=3`, `H=144`,
    `c_scale=0.6`, `ptr_c_scale=1.0`, `ptr_kl_weight=1.2`, R12+ `2-x` Bank/BIA Head-2 pointer probe)
  - `450` consecutive pure-R1 updates at `max_ticks=42000` (NO `--fork-stages-json` / NO `--fork-archive`)

Then runs full Dual-Layer Certification:
  - Step 2: Direct mirrored H2H vs `main_s18_search_v6`, `main_s17_search_v5`, `main_s16_search_v4`
            (24m 240g, Offside 200g, OOD25 250g, Long-4 @ 42k R1 200g, Long-4 @ 42k Forks 160g),
            `main_s15_search_v3` (24m 120g, Offside 100g), `arm_a_u422` (24m 120g, Offside 100g)
  - Step 3: Core Benchmarks (`TRAIN_R14` + `OOD25` 50g/map, `Offside Full` 9,800g)
  - Step 4: Full `pool_41` regression (all 41 on Offside, `200g` vs top 4 rush/cross threats,
            top-14+ on 24m `120g` [`200g` vs `audit_s1_main_s18`], `200g` Long-4 @ 42k vs ALL THREE
            frozen endurance breakers: `redteam_long4_endurance_s18`, `redteam_long4_endurance_s17`,
            `long4_endurance`) + Mechanistic Diagnostics (Offside `A_pre20`/R7 critic `dV_net`,
            Mondrian 500-snap BRF/GZ probs + raw `tower_ptr_logits(verb=P2)` + critic `dV_net`,
            `160g` Long-4 forks vs `DfaReferenceBot` & `GrandmasterDfaBot`,
            `192g` Pure-R1 R35-R45 Mirror on `bloon_circles/vortex/mondrian`)
  - Step 5: Dual-Layer Exploitability Audit:
            * Layer 5A: Standard 3-Seed x 400u `mode=28` Audit (`s1_main`, `s2_cross`, `s3_rush`;
              `200g` 24m on `{u100..u400}` + `200g` Offside on best iterate) + official
              `evaluate_single_policy_verdict(..., threshold=68.0)` over ALL `41 + 3 = 44` attackers
            * Layer 5B: Hard `mode=0` (`512/512` Pure vs v7, ZERO Bots) Specialist Red-Team (`400u`):
              `redteam_off100_s3_rush` & `redteam_long4_endurance`
  - Step 6: `deploy_router_s19_release.json` export, `66/66` CPU `verify_btdb_live_release.py`
            for both single checkpoint & router, disk hygiene pruning intermediates, and
            `logs/phase2_search_v7/summary.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

os.environ.setdefault("RAYON_NUM_THREADS", str(max(1, (os.cpu_count() or 12) - 1)))

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl.map_partitions import OOD25, resolve_map_paths
from scripts.eval_verdict_utils import evaluate_single_policy_verdict
from scripts.export_deploy_bundle import (
    ROUTER_SCHEMA,
    _format_portable_path,
    inspect_checkpoint_cpu,
    validate_members_compatibility,
)
from scripts.run_multimap_league import (
    BASE_PPO_FLAGS,
    EXPLOITER_PPO_FLAGS,
    LONG_ENDURANCE_MAPS,
    summarize_multimap_eval,
    validate_training_pool,
)
from scripts.run_phase2_search_ab import (
    _extract_offside_details,
    count_nan_lines,
)
from scripts.run_phase2_search_v3_graduation import _pack_verify
from scripts.run_phase2_search_v5 import (
    FIVE_MAP_ARCHIVE_REL,
    LONG4_ARCHIVE_REL,
    LONG4_MAPS,
    OFFSIDE_MAP_REL,
    _c_free_gb,
    _link_or_copy,
    _parse_train_curve,
    _run_cmd,
    _utc_now,
    _write_json_atomic,
    build_redteam_cmd,
    run_endurance_worker,
    run_h2h_worker,
)

PY_EXE = sys.executable

SEED_V7 = 220001
AUDIT_SEEDS_BASE = 220101
REDTEAM_OFF_SEED = 220201
REDTEAM_L4_SEED = 220202

# Source checkpoints & pools
V6_CKPT_REL = "checkpoints_phase2_v6/main_s18_search_v6.pt"
V5_CKPT_REL = "checkpoints_phase2_v5/main_s17_search_v5.pt"
V4_CKPT_REL = "checkpoints_phase2_v4/main_s16_search_v4.pt"
V3_CKPT_REL = "checkpoints_phase2_v3/main_s15_search_v3.pt"
ARM_A_U422_REL = "checkpoints_phase2_ab/arm_a_pure_rl/ckpt_u422.pt"
MAIN_C11_REL = "checkpoints_multimap_league/main_c11.pt"
POOL_35_REL = "checkpoints_phase2_v6/pool_35"

NEW_6_S18_OPPS: Tuple[Tuple[str, str], ...] = (
    ("main_s18_search_v6_snap", "checkpoints_phase2_v6/main_s18_search_v6.pt"),
    ("audit_s1_main_s18", "checkpoints_phase2_v6/audit_s1_main/best.pt"),
    ("audit_s2_cross_s18", "checkpoints_phase2_v6/audit_s2_cross/best.pt"),
    ("audit_s3_rush_s18", "checkpoints_phase2_v6/audit_s3_rush/best.pt"),
    ("redteam_off100_s3_rush_s18", "checkpoints_phase2_v6/redteam_off100_s3_rush/best.pt"),
    ("redteam_long4_endurance_s18", "checkpoints_phase2_v6/redteam_long4_endurance/best.pt"),
)

CROSS_INIT_REL = "checkpoints_offside_farm_s18/exp_farm18_cross/latest.pt"
RUSH_INIT_REL = "checkpoints_offside_farm_s18/offside_s18_rush_defender/ckpt_u500.pt"

ITERATES: Tuple[int, ...] = (100, 200, 300, 400)

TOP_OFFSIDE_200G_OPPS: Tuple[str, ...] = (
    "redteam_off100_s3_rush_s18",
    "redteam_off100_s3_rush_s17",
    "audit_s2_cross_s17",
    "off100_s3_rush",
)

TOP_MM_THREATS_MANDATORY: Tuple[str, ...] = (
    "audit_s1_main_s18",
    "main_s18_search_v6_snap",
    "main_s17_search_v5_snap",
    "audit_s1_main_s17",
    "redteam_long4_endurance_s18",
    "redteam_long4_endurance_s17",
    "long4_endurance",
    "main_s16_search_v4_snap",
    "audit_s1_main_s16",
    "audit_s1_main_s15",
    "audit_s1_main_s14",
    "main_s15_search_v3_snap",
    "arm_b_search_v1",
    "exp_main_c13",
)

# Exact Regime-Scoped Priors (0.0 for all inactive opponents in each regime!)
OFF_ACTIVE_WEIGHTS: Dict[str, float] = {
    "redteam_off100_s3_rush_s18": 0.16,
    "audit_s3_rush_s18": 0.11,
    "redteam_off100_s3_rush_s17": 0.07,
    "off100_s3_rush": 0.07,
    "audit_s3_rush_s15": 0.06,
    "audit_s2_cross_s18": 0.05,
    "audit_s2_cross_s17": 0.03,
    "audit_s3_rush_s16": 0.03,
    "audit_s3_rush_c11": 0.025,
    "audit_s3_rush_s14": 0.025,
    "audit_s3_rush_c9": 0.025,
    "exp_league_c13": 0.025,
    "main_s17_search_v5_snap": 0.09,
    "audit_s1_main_s14": 0.06,
    "main_s16_search_v4_snap": 0.05,
    "audit_s1_main_s15": 0.05,
    "audit_s1_main_s18": 0.04,
    "main_s15_search_v3_snap": 0.03,
}

L4_ACTIVE_WEIGHTS: Dict[str, float] = {
    "redteam_long4_endurance_s18": 0.22,
    "redteam_long4_endurance_s17": 0.16,
    "long4_endurance": 0.14,
    "audit_s1_main_s18": 0.08,
    "main_s17_search_v5_snap": 0.07,
    "main_s18_search_v6_snap": 0.06,
    "audit_s1_main_s17": 0.06,
    "main_s16_search_v4_snap": 0.05,
    "main_s15_search_v3_snap": 0.04,
    "audit_s1_main_s16": 0.04,
    "audit_s1_main_s15": 0.03,
    "arm_b_search_v1": 0.03,
    "audit_s1_main_s14": 0.02,
}

MM_ACTIVE_WEIGHTS: Dict[str, float] = {
    "audit_s1_main_s18": 0.16,
    "main_s17_search_v5_snap": 0.15,
    "audit_s1_main_s17": 0.11,
    "main_s16_search_v4_snap": 0.10,
    "arm_b_search_v1": 0.07,
    "audit_s1_main_s15": 0.07,
    "audit_s1_main_s16": 0.06,
    "main_s15_search_v3_snap": 0.05,
    "main_s18_search_v6_snap": 0.04,
    "audit_s1_main_s14": 0.04,
    "exp_main_c13": 0.03,
    "redteam_long4_endurance_s18": 0.07,
    "redteam_long4_endurance_s17": 0.05,
}

_SEARCH_V7_RE = re.compile(
    r"\[SEARCH U(?P<upd>\d+)\]\s+B=(?P<B>\d+)\s+"
    r"\(sp_roots=(?P<sp>\d+),\s*pfsp_roots=(?P<pfsp>\d+)\s*"
    r"(?:\[off=(?P<pfsp_off>\d+),\s*l4=(?P<pfsp_l4>\d+),\s*mm=(?P<pfsp_mm>\d+)\])?,\s*"
    r"unique_maps=(?P<umaps>\d+)\)\s+"
    r"K=(?P<K>\d+)\s+R=(?P<R>\d+)\s+H=(?P<H>\d+)\s+\|\s+"
    r"Q_spread=(?P<q_mean>[-+0-9.eE]+)\s+\(max\s+(?P<q_max>[-+0-9.eE]+)\)\s+\|\s+"
    r"n_ptr_targets=(?P<n_ptr>\d+)\s+\|\s+"
    r"KL\s+(?P<kl_b>[-+0-9.eE]+)->(?P<kl_a>[-+0-9.eE]+)\s+\|\s+"
    r"PtrKL\s+(?P<pkl_b>[-+0-9.eE]+)->(?P<pkl_a>[-+0-9.eE]+)\s+\|\s+"
    r"VF\s+(?P<vf_b>[-+0-9.eE]+)->(?P<vf_a>[-+0-9.eE]+)\s+\((?P<el>[0-9.]+)s\)"
)

_PFSP_ROTATE_RE = re.compile(
    r"\[V5-PFSP\]\s+Rotate@U(?P<upd>\d+):\s+slot(?P<slot>\d+)\[(?P<reg>OFF|L4|MM)\]\s+"
    r"(?P<old>[^\s]+)->(?P<new>[^\s]+)\s+\("
)

_PFSP_STARTUP_SLOT_RE = re.compile(
    r"slot(?P<slot>\d+)\[(?P<reg>OFF|L4|MM)\]=(?P<opp>[^(\s,]+)\("
)


def _log(msg: str, log_file: Optional[Path] = None) -> None:
    line = f"[{_utc_now()}][Phase2SearchV7] {msg}"
    print(line, flush=True)
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with open(log_file, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def _normalize_regime_scoped_weights(
    pool_names: Sequence[str],
    active_weights: Mapping[str, float],
    *,
    regime_label: str,
) -> Dict[str, float]:
    missing = [k for k in active_weights if k not in pool_names]
    if missing:
        raise ValueError(f"Weight keys for {regime_label} not in pool_41: {missing}")
    bad = [k for k, v in active_weights.items() if float(v) <= 0.0]
    if bad:
        raise ValueError(f"Non-positive active weight keys for {regime_label}: {bad}")
    tot = sum(float(v) for v in active_weights.values())
    if tot <= 0.0:
        raise ValueError(f"Total weight sum for {regime_label} must be > 0")
    out: Dict[str, float] = {}
    for nm in pool_names:
        if nm in active_weights:
            out[nm] = round(float(active_weights[nm]) / tot, 8)
        else:
            out[nm] = 0.0
    drift = round(1.0 - sum(out.values()), 8)
    if abs(drift) > 0:
        top_k = max(active_weights.keys(), key=lambda k: out[k])
        out[top_k] = round(out[top_k] + drift, 8)
    return out


def parse_search_v7_telemetry(
    train_log: Path,
    *,
    active_sets: Mapping[str, Set[str]],
    metrics_jsonl: Optional[Path] = None,
) -> Dict[str, Any]:
    if not train_log.is_file():
        return {"rounds": [], "count": 0, "nan_lines": -1, "masked_regime_violations": -1}
    text = train_log.read_text(encoding="utf-8", errors="replace")
    nan_lines = count_nan_lines(train_log)

    rounds: List[Dict[str, Any]] = []
    pfsp_rotations_by_reg: Dict[str, int] = {"OFF": 0, "L4": 0, "MM": 0}
    pfsp_unique_opps_by_reg: Dict[str, Set[str]] = {"OFF": set(), "L4": set(), "MM": set()}
    masked_violations: List[str] = []
    pfsp_header_lines: List[str] = []

    for line in text.splitlines():
        if line.startswith(("[PFSP-OFF] active=", "[PFSP-L4] active=", "[PFSP-MM] active=")):
            pfsp_header_lines.append(line.strip())
        if "[V5-PFSP] Startup K_sim=" in line:
            for ms in _PFSP_STARTUP_SLOT_RE.finditer(line):
                reg = ms.group("reg")
                opp = ms.group("opp")
                pfsp_unique_opps_by_reg[reg].add(opp)
                if opp not in active_sets.get(reg, set()):
                    masked_violations.append(f"Startup:slot{ms.group('slot')}[{reg}]={opp}")
        mr = _PFSP_ROTATE_RE.search(line)
        if mr:
            reg = mr.group("reg")
            opp_new = mr.group("new")
            pfsp_rotations_by_reg[reg] = pfsp_rotations_by_reg.get(reg, 0) + 1
            pfsp_unique_opps_by_reg[reg].add(opp_new)
            if opp_new not in active_sets.get(reg, set()):
                masked_violations.append(f"U{mr.group('upd')}:slot{mr.group('slot')}[{reg}]->{opp_new}")
        m = _SEARCH_V7_RE.search(line)
        if m:
            rounds.append({
                "upd": int(m.group("upd")),
                "B": int(m.group("B")),
                "sp_roots": int(m.group("sp")),
                "pfsp_roots": int(m.group("pfsp")),
                "pfsp_off_roots": int(m.group("pfsp_off")) if m.group("pfsp_off") is not None else 0,
                "pfsp_l4_roots": int(m.group("pfsp_l4")) if m.group("pfsp_l4") is not None else 0,
                "pfsp_mm_roots": int(m.group("pfsp_mm")) if m.group("pfsp_mm") is not None else 0,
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
    out: Dict[str, Any] = {
        "count": n,
        "nan_lines": nan_lines,
        "pfsp_regime_headers": pfsp_header_lines,
        "pfsp_rotations_by_regime": pfsp_rotations_by_reg,
        "pfsp_unique_opps_rotated_by_regime": {k: sorted(v) for k, v in pfsp_unique_opps_by_reg.items()},
        "pfsp_unique_counts_by_regime": {k: len(v) for k, v in pfsp_unique_opps_by_reg.items()},
        "masked_regime_violations": len(masked_violations),
        "masked_regime_violation_samples": masked_violations[:20],
        "rounds": rounds,
    }
    if n > 0:
        mean_q = sum(r["q_spread_mean"] for r in rounds) / n
        max_q = max(r["q_spread_max"] for r in rounds)
        mean_kl_b = sum(r["kl_before"] for r in rounds) / n
        mean_kl_a = sum(r["kl_after"] for r in rounds) / n
        mean_pkl_b = sum(r["ptr_kl_before"] for r in rounds) / n
        mean_pkl_a = sum(r["ptr_kl_after"] for r in rounds) / n
        mean_vf_b = sum(r["vf_before"] for r in rounds) / n
        mean_vf_a = sum(r["vf_after"] for r in rounds) / n
        tot_s = sum(r["elapsed_s"] for r in rounds)
        out.update({
            "first_upd": rounds[0]["upd"],
            "last_upd": rounds[-1]["upd"],
            "mean_sp_roots": round(sum(r["sp_roots"] for r in rounds) / n, 2),
            "mean_pfsp_roots": round(sum(r["pfsp_roots"] for r in rounds) / n, 2),
            "mean_pfsp_off_roots": round(sum(r["pfsp_off_roots"] for r in rounds) / n, 2),
            "mean_pfsp_l4_roots": round(sum(r["pfsp_l4_roots"] for r in rounds) / n, 2),
            "mean_pfsp_mm_roots": round(sum(r["pfsp_mm_roots"] for r in rounds) / n, 2),
            "total_pfsp_off_roots": sum(r["pfsp_off_roots"] for r in rounds),
            "total_pfsp_l4_roots": sum(r["pfsp_l4_roots"] for r in rounds),
            "total_pfsp_mm_roots": sum(r["pfsp_mm_roots"] for r in rounds),
            "mean_unique_maps": round(sum(r["unique_maps"] for r in rounds) / n, 2),
            "min_unique_maps": min(r["unique_maps"] for r in rounds),
            "max_unique_maps": max(r["unique_maps"] for r in rounds),
            "q_spread_mean_avg": round(mean_q, 5),
            "q_spread_max_overall": round(max_q, 5),
            "n_ptr_targets_total": sum(r["n_ptr_targets"] for r in rounds),
            "n_ptr_targets_mean": round(sum(r["n_ptr_targets"] for r in rounds) / n, 2),
            "kl_before_avg": round(mean_kl_b, 5),
            "kl_after_avg": round(mean_kl_a, 5),
            "kl_reduction_pct": round(100.0 * (mean_kl_b - mean_kl_a) / max(mean_kl_b, 1e-9), 2),
            "kl_improved_rounds": f"{sum(1 for r in rounds if r['kl_after'] < r['kl_before'])}/{n}",
            "ptr_kl_before_avg": round(mean_pkl_b, 5),
            "ptr_kl_after_avg": round(mean_pkl_a, 5),
            "ptr_kl_reduction_pct": round(100.0 * (mean_pkl_b - mean_pkl_a) / max(mean_pkl_b, 1e-9), 2),
            "ptr_kl_improved_rounds": f"{sum(1 for r in rounds if r['ptr_kl_after'] < r['ptr_kl_before'])}/{n}",
            "vf_before_avg": round(mean_vf_b, 5),
            "vf_after_avg": round(mean_vf_a, 5),
            "vf_improved_rounds": f"{sum(1 for r in rounds if r['vf_after'] <= r['vf_before'])}/{n}",
            "total_search_rollout_s": round(tot_s, 2),
            "mean_search_rollout_s": round(tot_s / n, 2),
        })

    pure_r1_tail: Dict[str, Any] = {}
    pure_r1_all: Dict[str, Any] = {}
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

        def _summarize_recs(sub: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
            if not sub:
                return {}

            def _agg(k: str) -> Dict[str, float]:
                vals = [float(r.get(k, 0.0) or 0.0) for r in sub]
                return {
                    "mean": round(sum(vals) / len(vals), 3),
                    "max": round(max(vals), 3),
                    "last": round(vals[-1], 3),
                }

            return {
                "n_logged_updates": len(sub),
                "upd_range": [
                    int(sub[0].get("update", sub[0].get("upd", 0))),
                    int(sub[-1].get("update", sub[-1].get("upd", 0))),
                ],
                "fork_prob_max": max(float(r.get("fork_prob", 0.0) or 0.0) for r in sub),
                "fp1_30_40": _agg("upg_f_30_40"),
                "brf_42": _agg("upg_f_brf_42"),
                "bank_x3": _agg("upg_f_bank_x3"),
                "bia_x4": _agg("upg_f_bia_x4"),
                "wasted_01_11": _agg("upg_f_wasted_01_11"),
                "farm_places": _agg("farm_places_upd"),
                "set_ace": _agg("set_ace_upd"),
                "wr_pct": _agg("wr_pct"),
                "avg_round": _agg("avg_round"),
            }

        tail_recs = [r for r in recs if 250 <= int(r.get("update", r.get("upd", 0))) <= 450]
        pure_r1_tail = _summarize_recs(tail_recs)
        pure_r1_all = _summarize_recs(recs)
    out["pure_r1_tail_u250_450"] = pure_r1_tail
    out["pure_r1_all_u1_450"] = pure_r1_all
    return out


def run_h2h_chunked(
    pairs: Sequence[Dict[str, Any]],
    *,
    work_dir: Path,
    tag: str,
    fork_h2h_pairs: Sequence[Dict[str, Any]] = (),
    chunk_size: int = 16,
    data_dir: str = "data",
    log_file: Optional[Path] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    work_dir.mkdir(parents=True, exist_ok=True)
    merged: Dict[str, Any] = {}
    merged_forks: Dict[str, Any] = {}
    pairs_list = list(pairs)
    fork_list = list(fork_h2h_pairs)
    n_chunks = max(1, (len(pairs_list) + chunk_size - 1) // chunk_size) if pairs_list else 1
    for c_i in range(n_chunks):
        chunk_p = pairs_list[c_i * chunk_size : (c_i + 1) * chunk_size]
        chunk_f = fork_list if c_i == n_chunks - 1 else []
        if not chunk_p and not chunk_f:
            continue
        job_p = work_dir / f"h2h_{tag}_c{c_i}.json"
        out_p = work_dir / f"h2h_{tag}_c{c_i}_out.json"
        _write_json_atomic(
            job_p,
            {"data_dir": data_dir, "out_json": str(out_p), "pairs": chunk_p, "fork_h2h_pairs": chunk_f},
        )
        _run_cmd(
            [PY_EXE, str(Path(__file__).resolve()), "--h2h-worker-json", str(job_p)],
            log_path=log_file,
            label=f"h2h:{tag}:c{c_i}",
        )
        data = json.loads(out_p.read_text(encoding="utf-8"))
        merged.update(data.get("results") or {})
        merged_forks.update(data.get("fork_h2h_results") or {})
    return merged, merged_forks


# =============================================================================
# STEP 0: Disk Check, Full pool_41 (ZERO Pruning!) & Regime-Scoped Priors
# =============================================================================

def setup_step0(
    *,
    ckpt_root: Path,
    log_root: Path,
    campaign_log: Path,
    data_dir: str = "data",
) -> Dict[str, Any]:
    free_gb = _c_free_gb()
    slot_paths, unique_paths, leak_audit = validate_training_pool(maps_dir=str(Path(data_dir) / "maps"))
    if len(leak_audit["offending_slugs"]) != 0:
        raise RuntimeError(f"Zero-leakage check failed: {leak_audit}")

    pool_35_dir = REPO_ROOT / POOL_35_REL
    src_35 = sorted(pool_35_dir.glob("*.pt"))
    if len(src_35) != 35:
        raise RuntimeError(f"Expected 35 .pt files in {pool_35_dir}, found {len(src_35)}")

    entries_41: Dict[str, Path] = {p.stem: p for p in src_35}
    for nm, rel in NEW_6_S18_OPPS:
        src = REPO_ROOT / rel
        if not src.is_file():
            raise FileNotFoundError(f"Missing new s18 opponent for pool_41 ({nm}): {src}")
        entries_41[nm] = src
    if len(entries_41) != 41:
        raise RuntimeError(f"Expected exactly 41 opponents in pool_41, got {len(entries_41)}")

    pool_41_dir = ckpt_root / "pool_41"
    pool_41_dir.mkdir(parents=True, exist_ok=True)
    wanted_41 = {f"{nm}.pt" for nm in entries_41}
    for old in pool_41_dir.glob("*.pt"):
        if old.name not in wanted_41:
            old.unlink()
    for nm, src in sorted(entries_41.items()):
        _link_or_copy(src, pool_41_dir / f"{nm}.pt")
    pool_41_names = sorted(entries_41.keys())
    actual_cnt = len(list(pool_41_dir.glob("*.pt")))
    if actual_cnt != 41:
        raise RuntimeError(f"Expected 41 .pt files in {pool_41_dir}, got {actual_cnt}")

    # Regime-scoped normalized weights (EXACT 41 keys in every dict; 0.0 for inactive opponents!)
    w_off = _normalize_regime_scoped_weights(pool_41_names, OFF_ACTIVE_WEIGHTS, regime_label="OFF")
    w_l4 = _normalize_regime_scoped_weights(pool_41_names, L4_ACTIVE_WEIGHTS, regime_label="L4")
    w_mm = _normalize_regime_scoped_weights(pool_41_names, MM_ACTIVE_WEIGHTS, regime_label="MM")

    # Pooled weights (union average across active regimes, normalized; all 41 keys present)
    pooled_raw = {nm: (w_off[nm] + w_l4[nm] + w_mm[nm]) / 3.0 for nm in pool_41_names}
    pooled_active = {nm: v for nm, v in pooled_raw.items() if v > 0.0}
    w_pooled = _normalize_regime_scoped_weights(pool_41_names, pooled_active, regime_label="POOLED")

    k_off = sum(1 for v in w_off.values() if v > 0.0)
    k_l4 = sum(1 for v in w_l4.values() if v > 0.0)
    k_mm = sum(1 for v in w_mm.values() if v > 0.0)
    if k_off != 18 or k_l4 != 13 or k_mm != 13:
        raise RuntimeError(f"Unexpected active regime counts: OFF={k_off}, L4={k_l4}, MM={k_mm} (expected 18/13/13)")

    # Verify ZERO Offside-rusher pollution in L4 & MM, ZERO Long-4-only pollution in OFF
    rusher_tokens = ("rush", "cross", "jugg", "exp_league_c13")
    l4_bad = [nm for nm, v in w_l4.items() if v > 0.0 and any(tok in nm for tok in rusher_tokens)]
    mm_bad = [nm for nm, v in w_mm.items() if v > 0.0 and any(tok in nm for tok in rusher_tokens)]
    off_bad = [nm for nm, v in w_off.items() if v > 0.0 and "long4" in nm]
    if l4_bad or mm_bad or off_bad:
        raise RuntimeError(f"Regime pollution detected! l4_bad={l4_bad}, mm_bad={mm_bad}, off_bad={off_bad}")

    pfsp_init_path = log_root / "pfsp_init_weights_v7.json"
    _write_json_atomic(
        pfsp_init_path,
        {
            "schema": "v5_pfsp_init_weights_v2_regime_scoped",
            "created_utc": _utc_now(),
            "regime_scoped": True,
            "single_cap_off": 0.20,
            "single_cap_l4": 0.28,
            "single_cap_mm": 0.22,
            "pool_count": len(pool_41_names),
            "active_counts": {"off": k_off, "l4": k_l4, "mm": k_mm},
            "pool_names": pool_41_names,
            "weights": w_pooled,
            "off_weights": w_off,
            "long4_weights": w_l4,
            "mm_weights": w_mm,
        },
    )

    # Layer 5B Red-Team Long-4 endurance fork schedule (exact Phase-A, v5, v6 parity: 0.20->0.0 over u0..250)
    rt_fork_path = log_root / "fork_stages_redteam_long4.json"
    _write_json_atomic(
        rt_fork_path,
        {
            "schema": "v5_fork_stages_v1",
            "description": (
                "Layer-5B Hard mode=0 Red-Team Long-4 endurance fork curriculum (exact Phase-A/v5/v6 parity): "
                "anneal 0.20 -> 0.0 over u0..250, then 0.0 pure R1 over u250..400."
            ),
            "stages": [
                {
                    "name": "long4_brf_gz_anneal_20_to_0",
                    "start_upd": 0,
                    "end_upd": 250,
                    "schedule": "linear",
                    "prob_start": 0.20,
                    "prob_end": 0.0,
                    "archives": [{"path": FIVE_MAP_ARCHIVE_REL, "weight": 1.0}],
                },
                {
                    "name": "long4_pure_r1_tail",
                    "start_upd": 250,
                    "end_upd": 400,
                    "schedule": "linear",
                    "prob_start": 0.0,
                    "prob_end": 0.0,
                    "archives": [{"path": FIVE_MAP_ARCHIVE_REL, "weight": 1.0}],
                },
            ],
        },
    )

    l4_3brk_mass = round(
        100.0 * (w_l4["redteam_long4_endurance_s18"] + w_l4["redteam_long4_endurance_s17"] + w_l4["long4_endurance"]),
        2,
    )
    off_macro_keys = (
        "main_s17_search_v5_snap",
        "audit_s1_main_s14",
        "main_s16_search_v4_snap",
        "audit_s1_main_s15",
        "audit_s1_main_s18",
        "main_s15_search_v3_snap",
    )
    off_macro_mass = round(100.0 * sum(w_off[k] for k in off_macro_keys), 2)
    off_rush_mass = round(100.0 - off_macro_mass, 2)

    _log(
        f"Step 0 ready | C: free={free_gb:.2f} GB | slots={len(slot_paths)} unique_maps={len(unique_paths)} "
        f"ood25_leak={len(leak_audit['offending_slugs'])} | pool_41={len(pool_41_names)} (ZERO pruning!) | "
        f"Regime-Scoped PFSP: OFF={k_off}/41 (rush/cross={off_rush_mass}%, macro={off_macro_mass}%, cap=0.20), "
        f"L4={k_l4}/41 (3 breakers={l4_3brk_mass}%, 0% rushers, cap=0.28), "
        f"MM={k_mm}/41 (0% rushers, cap=0.22) | sums=({sum(w_pooled.values()):.6f}, {sum(w_off.values()):.6f}, "
        f"{sum(w_l4.values()):.6f}, {sum(w_mm.values()):.6f})",
        campaign_log,
    )
    return {
        "c_free_gb_start": free_gb,
        "slot_paths": slot_paths,
        "unique_paths": unique_paths,
        "leak_audit": leak_audit,
        "pool_41_dir": str(pool_41_dir),
        "pool_41_names": pool_41_names,
        "pfsp_init_path": str(pfsp_init_path),
        "rt_fork_path": str(rt_fork_path),
        "off_weights": w_off,
        "long4_weights": w_l4,
        "mm_weights": w_mm,
        "weights": w_pooled,
        "active_counts": {"off": k_off, "l4": k_l4, "mm": k_mm},
        "off_rush_cross_pct": off_rush_mass,
        "off_macro_pct": off_macro_mass,
        "l4_three_breakers_pct": l4_3brk_mass,
    }


def build_train_search_v7_cmd(
    *,
    slot_paths: Sequence[str],
    init_ckpt: Path,
    pool_41_dir: Path,
    pfsp_init_path: Path,
    save_dir: Path,
    log_file: Path,
    data_dir: str = "data",
) -> List[str]:
    return [
        PY_EXE, "-m", "rl.train_v5",
        "--data-dir", data_dir,
        "--map-paths", *list(slot_paths),
        "--init-ckpt", str(init_ckpt),
        "--tower-encoder-mode", "decoupled_v1",
        "--decoupled-ptr-query",
        "--legal-target-cond",
        "--map-summary-dim", "48",
        # NO --reset-ace-p2-crater-lift, NO --reset-critic-farm-inc-res-only, NO --fork-stages-json / --fork-archive!
        # Pure RL invariants (NO --forbid-subbrf-farm-p2!)
        "--sim2real",
        "--shaping", "0.0",
        "--kl-anchor-coef", "0.0",
        "--wait1-only",
        "--disable-reserve",
        "--no-dual-selfplay",
        "--v4-league-frac", "0",
        "--allow-hash-mismatch",
        "--mode", "35",
        "--num-envs", "256",
        "--rollout-steps", "256",
        "--ppo-epochs", "2",
        "--minibatches", "8",
        "--updates", "450",
        "--save-every", "150",
        "--max-ticks", "42000",
        "--seed", str(SEED_V7),
        "--lr", "4.0e-5",
        "--lr-end", "1.2e-5",
        "--critic-lr", "1.8e-4",
        "--critic-warmup-updates", "8",
        "--ent-coef", "0.0011",
        "--ent-coef-end", "0.00028",
        "--sub-ent-mult", "0.06",
        "--actor-adam-eps", "1e-7",
        "--clip-coef", "0.15",
        "--target-kl", "0.02",
        "--gamma", "1.0",
        "--gae-lambda", "0.996",
        # Regime-Scoped 3-Regime Locked PFSP (2 Off / 3 L4 / 3 MM, ZERO Offside-rusher pollution in L4 & MM!)
        "--league-dir", str(pool_41_dir),
        "--league-frac", "0.8462",
        "--pfsp-regime-scoped",
        "--pfsp-mode", "nash_adapt",
        "--pfsp-k-sim", "8",
        "--pfsp-offside-slots", "2",
        "--pfsp-long4-slots", "3",
        "--pfsp-switch-every", "1",
        "--pfsp-nash-min-explore", "20",
        "--pfsp-nash-min-floor", "0.015",
        "--pfsp-nash-single-cap", "0.22",
        "--pfsp-continuous-severity",
        "--pfsp-offside-track",
        "--pfsp-init-weights-json", str(pfsp_init_path),
        # Search v7 (8 SP + 16 PFSP [4 off, 6 l4, 6 mm], R12+ 2-x Bank/BIA ptr probe, Head-2 PtrKL)
        "--search-every", "12",
        "--search-roots", "8",
        "--search-pfsp-roots", "16",
        "--search-pfsp-offside-roots", "4",
        "--search-pfsp-long4-roots", "6",
        "--search-max-per-map", "3",
        "--search-k", "8",
        "--search-r", "8",
        "--search-h", "144",
        "--search-c-scale", "0.6",
        "--search-ptr-c-scale", "1.0",
        "--search-ptr-kl-weight", "1.2",
        "--search-distill-actor-lr", "1.3e-4",
        "--search-distill-critic-lr", "1.8e-4",
        "--search-distill-steps", "3",
        "--search-probe-ptr",
        "--force-macro-probe",
        "--save-dir", str(save_dir),
        "--run-name", "phase2_v7_main_s19_search_v7",
        "--log-file", str(log_file),
    ]


# =============================================================================
# STEP 6: Release Router Export & Dual-Layer Scorecard
# =============================================================================

def export_s19_deploy_router(
    *,
    main_v7_ckpt: Path,
    indoor_pools_rescue_ckpt: Path,
    out_path: Path,
    indoor_pools_wr_pct: float,
    enable_indoor_pools_rescue: bool,
    campaign_log: Path,
) -> Dict[str, Any]:
    def _build_single_route(route_name: str, label: str, mem_name: str, ckpt_p: Path) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        abs_p = ckpt_p.resolve()
        info = inspect_checkpoint_cpu(abs_p, fallback_name=mem_name)
        port_p = _format_portable_path(abs_p, repo_root=REPO_ROOT)
        mem: Dict[str, Any] = {
            "name": mem_name,
            "weight": 1.0,
            "weight_pct": 100.0,
            "raw_weight": 1.0,
            "path": port_p,
            "abs_path": str(abs_p).replace("\\", "/"),
            **info,
        }
        route_env, _ = validate_members_compatibility(
            [mem], allow_version_mismatch=True, strict_sim_hash=False, payoff_env=None, emit_warnings=False
        )
        return {
            "route_name": route_name,
            "label": label,
            "source_weights_key": "single_ckpt",
            "weights_sum": 1.0,
            "weight_drift": 0.0,
            "eff_support": 1.0,
            "num_active_members": 1,
            "env": route_env,
            "weights": {mem_name: 1.0},
            "paths": {mem_name: mem["path"]},
            "members": [mem],
        }, mem

    off_node, off_mem = _build_single_route("offside", "offside", "main_s19_search_v7", main_v7_ckpt)
    def_node, def_mem = _build_single_route("default", "multimap", "main_s19_search_v7", main_v7_ckpt)

    routes: Dict[str, Any] = {"offside": off_node, "default": def_node}
    exact_map_routes = ["offside"]
    all_members: List[Tuple[str, Dict[str, Any]]] = [("offside", off_mem), ("default", def_mem)]

    if enable_indoor_pools_rescue:
        ip_node, ip_mem = _build_single_route("indoor_pools", "indoor_pools", "main_c11", indoor_pools_rescue_ckpt)
        routes["indoor_pools"] = ip_node
        exact_map_routes.append("indoor_pools")
        all_members.append(("indoor_pools", ip_mem))

    tagged_members = [{**m, "name": f"{rp}:{m['name']}"} for rp, m in all_members]
    combined_env, warns = validate_members_compatibility(
        tagged_members, allow_version_mismatch=True, strict_sim_hash=False, payoff_env=None, emit_warnings=False
    )
    unique_paths = {m["abs_path"] for _, m in all_members}
    payload: Dict[str, Any] = {
        "schema": ROUTER_SCHEMA,
        "created_utc": _utc_now(),
        "description": (
            "Phase-2 Search v7 66-map release router: main_s19_search_v7 across "
            + ("65 maps + main_c11 rescue route for indoor_pools (86% WR)." if enable_indoor_pools_rescue else "all 66 maps (single champion).")
        ),
        "routing_policy": {
            "exact_map_routes": exact_map_routes,
            "fallback_route": "default",
            "default_route_alias": "multimap",
            "indoor_pools_rescue_enabled": bool(enable_indoor_pools_rescue),
            "main_s19_search_v7_indoor_pools_wr_pct": round(float(indoor_pools_wr_pct), 2),
        },
        "env": combined_env,
        "routes": routes,
        "dedup_checkpoint_count": len(unique_paths),
        "total_route_member_slots": len(all_members),
        "warnings": warns,
    }
    _write_json_atomic(out_path, payload)

    check_code = "\n".join([
        "import json, os",
        "os.environ['CUDA_VISIBLE_DEVICES'] = ''",
        "from btdb_live.v5_adapter import V5LiveAgent",
        f"a = V5LiveAgent(router_json=r'{out_path}', map_slug='offside', device='cpu', deterministic=True, seed=2026)",
        "res = {'unique_models': a.num_unique_loaded_models, 'routes': {}}",
        "for m in ('offside', 'indoor_pools', 'bloon_circles', 'mondrian'):",
        "    a.set_map(m)",
        "    res['routes'][m] = {'route': a.active_route, 'label': a.active_route_label, 'member': a.active_member.name}",
        "print(json.dumps(res))",
    ])
    env_cpu = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    proc = subprocess.run([PY_EXE, "-c", check_code], cwd=str(REPO_ROOT), capture_output=True, text=True, check=True, env=env_cpu)
    smoke = json.loads(proc.stdout.strip().splitlines()[-1])
    payload["cpu_route_switch_smoke"] = smoke
    _write_json_atomic(out_path, payload)
    _log(f"Exported deploy_router_s19_release -> {out_path} | smoke={smoke}", campaign_log)
    return payload


def evaluate_dual_layer_scorecard(summary: Mapping[str, Any]) -> Dict[str, Any]:
    h2h = summary["direct_h2h"]
    mm = summary["multimap_eval"]["main_s19_search_v7"]
    off = summary["offside_eval"]["main_s19_search_v7"]
    l5a = summary["layer5a_audit_3seed_400u"]
    l5b = summary["layer5b_hard_mode0_redteam"]
    verdict_44 = l5a["official_verdict_68"]
    st = summary["training"]["main_s19_search_v7"]["search_telemetry"]
    v66_single = summary["verify_66map_search_v7"]
    v66_router = summary["deploy_router_s19"]["verify_66map"]
    diag_ab = summary["diagnostics_ab"]
    end_p = summary["endurance_and_ptr_probe"]

    # Gate 1: Direct H2H >= v6, v5, v4 + beats v3 & Arm A
    vs_v6_mm = float(h2h["v7_vs_v6_mm24"]["wr_pct"])
    vs_v6_off = float(h2h["v7_vs_v6_off"]["wr_pct"])
    vs_v6_ood = float(h2h["v7_vs_v6_ood25"]["wr_pct"])
    vs_v6_l4_r1 = float(h2h["v7_vs_v6_long4_42k_r1"]["wr_pct"])
    vs_v6_l4_fk = float(h2h["v7_vs_v6_long4_42k_forks"]["wr_pct"])

    vs_v5_mm = float(h2h["v7_vs_v5_mm24"]["wr_pct"])
    vs_v5_off = float(h2h["v7_vs_v5_off"]["wr_pct"])
    vs_v5_ood = float(h2h["v7_vs_v5_ood25"]["wr_pct"])
    vs_v5_l4_r1 = float(h2h["v7_vs_v5_long4_42k_r1"]["wr_pct"])
    vs_v5_l4_fk = float(h2h["v7_vs_v5_long4_42k_forks"]["wr_pct"])

    vs_v4_mm = float(h2h["v7_vs_v4_mm24"]["wr_pct"])
    vs_v4_off = float(h2h["v7_vs_v4_off"]["wr_pct"])
    vs_v4_ood = float(h2h["v7_vs_v4_ood25"]["wr_pct"])
    vs_v4_l4_r1 = float(h2h["v7_vs_v4_long4_42k_r1"]["wr_pct"])
    vs_v4_l4_fk = float(h2h["v7_vs_v4_long4_42k_forks"]["wr_pct"])

    vs_v3_mm = float(h2h["v7_vs_v3_mm24"]["wr_pct"])
    vs_v3_off = float(h2h["v7_vs_v3_off"]["wr_pct"])
    vs_a_mm = float(h2h["v7_vs_arm_a_mm24"]["wr_pct"])
    vs_a_off = float(h2h["v7_vs_arm_a_off"]["wr_pct"])

    beats_v6 = (
        0.5 * (vs_v6_mm + vs_v6_off) >= 50.0
        and min(vs_v6_mm, vs_v6_off) >= 47.0
        and ((vs_v6_mm + vs_v6_off + vs_v6_ood + vs_v6_l4_r1) / 4.0) >= 50.0
    )
    beats_v5 = (
        0.5 * (vs_v5_mm + vs_v5_off) >= 50.0
        and min(vs_v5_mm, vs_v5_off) >= 47.0
        and ((vs_v5_mm + vs_v5_off + vs_v5_ood + vs_v5_l4_r1) / 4.0) >= 50.0
    )
    beats_v4 = (
        vs_v4_l4_r1 >= 50.0
        and 0.5 * (vs_v4_mm + vs_v4_off) >= 50.0
        and min(vs_v4_mm, vs_v4_off) >= 47.0
        and ((vs_v4_mm + vs_v4_off + vs_v4_ood + vs_v4_l4_r1) / 4.0) > 50.0
    )
    beats_v3 = 0.5 * (vs_v3_mm + vs_v3_off) >= 50.0 and min(vs_v3_mm, vs_v3_off) >= 48.0
    beats_a = 0.5 * (vs_a_mm + vs_a_off) >= 55.0 and min(vs_a_mm, vs_a_off) >= 50.0
    g1_pass = bool(beats_v6 and beats_v5 and beats_v4 and beats_v3 and beats_a)

    # Gate 2A: Official 44-attacker single-policy verdict (<= 68%)
    g2a_pass = bool(verdict_44.get("passed", False))

    # Gate 2B: Layer 5B Hard mode=0 Red-Team breakers (both <= 68% vs s16's 71.75% & 84.00%!)
    rt_off_wr = float(l5b["exploiters"]["redteam_off100_s3_rush"]["best_wr_pct"])
    rt_l4_wr = float(l5b["exploiters"]["redteam_long4_endurance"]["best_wr_pct"])
    rt_l4_fk_wr = float(l5b["exploiters"]["redteam_long4_endurance"]["long4_forks_160g"]["wr_pct"])
    g2b_pass = bool(rt_off_wr <= 68.0 and rt_l4_wr <= 68.0)
    dominates_s16_layer2b = bool(rt_off_wr < 71.75 and rt_l4_wr < 84.00)

    # Gate 3: Core benchmarks (zero regressions)
    g3_train = float(mm["train_r14_mean_wr"]) >= 96.5 and float(mm["train_r14_worst_wr"]) >= 88.0
    g3_ood_abs = float(mm["ood25_mean_wr"]) >= 92.5
    g3_off = (
        float(off["dfa_ref_wr"]) >= 97.0
        and float(off["r13_punisher_wr"]) >= 96.0
        and float(off["m4_mean_wr"]) >= 88.0
        and float(off["m4_worst_wr"]) >= 75.0
        and bool(off["m5_all_3_pass"])
    )
    g3_pass = bool(g3_train and g3_ood_abs and g3_off)

    # Gate 4: Mechanistic + Search v7 + 66-map CPU Live Verify
    mond_p = end_p["ptr_and_critic_probe"]["mondrian_cash_ready_snaps"]
    brf_dv = float(diag_ab["check1c_mondrian_brf30_gz03_critic_dv"]["brf_30_to_40"]["models"]["main_s19_search_v7"]["dV_net"]["mean"])
    pre20_01_dv = float(diag_ab["check1_critic_dv_offside"]["models"]["main_s19_search_v7"]["farm_00_to_01"]["dV_net"]["mean"])
    gz_p_joint = float(mond_p["policy_probs"]["gz_03_to_04"]["joint_p_pct"] or 0.0)
    brf30_p_joint = float(mond_p["policy_probs"]["brf_30_to_40"]["joint_p_pct"] or 0.0)
    brf42_p_joint = float(mond_p["policy_probs"]["brf_4x_to_42"]["joint_p_pct"] or 0.0)
    g4_search = (
        int(st.get("count", 0)) > 0
        and float(st.get("q_spread_mean_avg", 0.0)) > 0.02
        and float(st.get("kl_after_avg", 99.0)) < float(st.get("kl_before_avg", 0.0))
        and int(st.get("nan_lines", 1)) == 0
        and int(st.get("masked_regime_violations", 1)) == 0
    )
    g4_live = bool(v66_single.get("all_passed", False) and v66_router.get("all_passed", False))
    g4_pass = bool(brf_dv > 0.0 and g4_search and g4_live)

    # Promotion criterion:
    # Gate 1 (>= v4, v5, v6) + Gate 2A (44-atk <=68%) + Gate 3 + Gate 4 + strictly beats s16 on Layer 2B (Off <71.75% AND L4 <84.00%)
    promote_live_default = bool(g1_pass and g2a_pass and dominates_s16_layer2b and g3_pass and g4_pass)

    return {
        "gate1_direct_h2h": {
            "passed": g1_pass,
            "beats_v6": beats_v6,
            "beats_v5": beats_v5,
            "beats_v4": beats_v4,
            "beats_v3": beats_v3,
            "beats_arm_a": beats_a,
            "v7_vs_v6_mm24": vs_v6_mm,
            "v7_vs_v6_off": vs_v6_off,
            "v7_vs_v6_ood25": vs_v6_ood,
            "v7_vs_v6_long4_42k_r1": vs_v6_l4_r1,
            "v7_vs_v6_long4_42k_forks": vs_v6_l4_fk,
            "v7_vs_v5_mm24": vs_v5_mm,
            "v7_vs_v5_off": vs_v5_off,
            "v7_vs_v5_ood25": vs_v5_ood,
            "v7_vs_v5_long4_42k_r1": vs_v5_l4_r1,
            "v7_vs_v5_long4_42k_forks": vs_v5_l4_fk,
            "v7_vs_v4_mm24": vs_v4_mm,
            "v7_vs_v4_off": vs_v4_off,
            "v7_vs_v4_ood25": vs_v4_ood,
            "v7_vs_v4_long4_42k_r1": vs_v4_l4_r1,
            "v7_vs_v4_long4_42k_forks": vs_v4_l4_fk,
            "v7_vs_v3_mm24": vs_v3_mm,
            "v7_vs_v3_off": vs_v3_off,
            "v7_vs_arm_a_mm24": vs_a_mm,
            "v7_vs_arm_a_off": vs_a_off,
        },
        "gate2a_official_44_attacker_verdict": {
            "passed": g2a_pass,
            "status": str(verdict_44.get("status", "FAIL")),
            "effective_worst_attacker_wr": float(verdict_44.get("effective_worst_attacker_wr", 100.0)),
            "effective_worst_attacker_name": str(verdict_44.get("effective_worst_attacker_name", "")),
            "fresh_3seed_mm24_worst": float(l5a["mm24_worst_wr"]),
            "fresh_3seed_offside_worst": float(l5a["offside_worst_wr"]),
        },
        "gate2b_hard_mode0_redteam": {
            "passed": g2b_pass,
            "strictly_dominates_s16": dominates_s16_layer2b,
            "redteam_off100_s3_rush_wr": rt_off_wr,
            "redteam_long4_endurance_r1_wr": rt_l4_wr,
            "redteam_long4_endurance_forks_wr": rt_l4_fk_wr,
            "s16_ref_off100_s3_rush_wr": 71.75,
            "s16_ref_long4_endurance_r1_wr": 84.00,
            "s17_ref_off100_s3_rush_wr": 87.50,
            "s17_ref_long4_endurance_r1_wr": 79.00,
            "s18_ref_off100_s3_rush_wr": 74.75,
            "s18_ref_long4_endurance_r1_wr": 90.00,
        },
        "gate3_core_benchmarks": {
            "passed": g3_pass,
            "train_r14_ok": g3_train,
            "ood25_abs_ok": g3_ood_abs,
            "offside_full_ok": g3_off,
            "train_r14_wr": float(mm["train_r14_mean_wr"]),
            "train_r14_worst_wr": float(mm["train_r14_worst_wr"]),
            "ood25_wr": float(mm["ood25_mean_wr"]),
            "indoor_pools_wr": float(mm.get("indoor_pools_wr", 0.0)),
            "dfa_ref_wr": float(off["dfa_ref_wr"]),
            "r13_punisher_wr": float(off["r13_punisher_wr"]),
            "m4_mean_wr": float(off["m4_mean_wr"]),
            "m4_worst_wr": float(off["m4_worst_wr"]),
            "m5_passed_count": int(off["m5_passed_count"]),
        },
        "gate4_mechanistic_search_live": {
            "passed": g4_pass,
            "brf_30_to_40_dv": brf_dv,
            "offside_pre20_00_to_01_dv": pre20_01_dv,
            "mondrian_brf30_joint_p_pct": brf30_p_joint,
            "mondrian_brf42_joint_p_pct": brf42_p_joint,
            "mondrian_gz03_joint_p_pct": gz_p_joint,
            "masked_regime_violations": int(st.get("masked_regime_violations", -1)),
            "search_ok": g4_search,
            "live_66map_ok": g4_live,
        },
        "promote_btdb_live_default": promote_live_default,
        "all_dual_layer_gates_passed": bool(g1_pass and g2a_pass and g2b_pass and g3_pass and g4_pass),
    }


def _done_marker(log_root: Path, step_name: str) -> Path:
    return log_root / f".done_{step_name}.json"


def _mark_done(log_root: Path, step_name: str, payload: Mapping[str, Any]) -> None:
    _write_json_atomic(_done_marker(log_root, step_name), {"completed_utc": _utc_now(), **payload})


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Phase-2 Search v7 Grand-Unification Training & Dual-Layer Certification.")
    ap.add_argument("--ckpt-root", type=str, default="checkpoints_phase2_v7")
    ap.add_argument("--log-root", type=str, default="logs/phase2_search_v7")
    ap.add_argument("--data-dir", type=str, default="data")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--skip-prune", action="store_true")
    ap.add_argument("--h2h-worker-json", type=str, default="")
    ap.add_argument("--endurance-worker-json", type=str, default="")
    args = ap.parse_args(argv)

    if args.h2h_worker_json:
        return run_h2h_worker(Path(args.h2h_worker_json))
    if args.endurance_worker_json:
        return run_endurance_worker(Path(args.endurance_worker_json))

    t_campaign_start = time.perf_counter()
    ckpt_root = REPO_ROOT / args.ckpt_root
    log_root = REPO_ROOT / args.log_root
    ckpt_root.mkdir(parents=True, exist_ok=True)
    log_root.mkdir(parents=True, exist_ok=True)
    campaign_log = log_root / "campaign.log"

    v6_ckpt = REPO_ROOT / V6_CKPT_REL
    v5_ckpt = REPO_ROOT / V5_CKPT_REL
    v4_ckpt = REPO_ROOT / V4_CKPT_REL
    v3_ckpt = REPO_ROOT / V3_CKPT_REL
    arm_a_ckpt = REPO_ROOT / ARM_A_U422_REL
    main_c11 = REPO_ROOT / MAIN_C11_REL
    cross_init = REPO_ROOT / CROSS_INIT_REL
    rush_init = REPO_ROOT / RUSH_INIT_REL
    long4_arch = REPO_ROOT / LONG4_ARCHIVE_REL
    for req_p in (v6_ckpt, v5_ckpt, v4_ckpt, v3_ckpt, main_c11, cross_init, rush_init, long4_arch):
        if not req_p.is_file():
            raise FileNotFoundError(f"Required input missing: {req_p}")

    # =========================================================================
    # STEP 0 — Disk Check, Full pool_41 (ZERO Pruning!) & Regime-Scoped Priors
    # =========================================================================
    step0 = setup_step0(ckpt_root=ckpt_root, log_root=log_root, campaign_log=campaign_log, data_dir=args.data_dir)
    slot_paths: List[str] = step0["slot_paths"]
    unique_paths: List[str] = step0["unique_paths"]
    pool_41_dir = Path(step0["pool_41_dir"])
    pool_41_names: List[str] = step0["pool_41_names"]
    pfsp_init_path = Path(step0["pfsp_init_path"])
    rt_fork_path = Path(step0["rt_fork_path"])

    active_sets: Dict[str, Set[str]] = {
        "OFF": set(OFF_ACTIVE_WEIGHTS.keys()),
        "L4": set(L4_ACTIVE_WEIGHTS.keys()),
        "MM": set(MM_ACTIVE_WEIGHTS.keys()),
    }

    offside_map = resolve_map_paths(["offside"], maps_dir=str(Path(args.data_dir) / "maps"))
    ood25_paths = resolve_map_paths(OOD25, maps_dir=str(Path(args.data_dir) / "maps"))
    long4_paths = resolve_map_paths(LONG_ENDURANCE_MAPS, maps_dir=str(Path(args.data_dir) / "maps"))

    train_dir = ckpt_root / "main_s19_run"
    train_log = log_root / "train_main_s19_search_v7.log"
    main_v7_release = ckpt_root / "main_s19_search_v7.pt"

    train_cmd = build_train_search_v7_cmd(
        slot_paths=slot_paths,
        init_ckpt=v6_ckpt,
        pool_41_dir=pool_41_dir,
        pfsp_init_path=pfsp_init_path,
        save_dir=train_dir,
        log_file=train_log,
        data_dir=args.data_dir,
    )

    if args.dry_run:
        assert len(pool_41_names) == 41
        assert len(step0["leak_audit"]["offending_slugs"]) == 0
        assert "--forbid-subbrf-farm-p2" not in train_cmd
        assert "--reset-ace-p2-crater-lift" not in train_cmd
        assert "--reset-critic-farm-inc-res-only" not in train_cmd
        assert "--fork-stages-json" not in train_cmd
        assert "--fork-archive" not in train_cmd
        assert "--pfsp-regime-scoped" in train_cmd
        assert "--pfsp-init-weights-json" in train_cmd
        assert "--search-probe-ptr" in train_cmd
        assert "--force-macro-probe" in train_cmd
        assert step0["active_counts"] == {"off": 18, "l4": 13, "mm": 13}
        assert len(step0["off_weights"]) == 41
        assert len(step0["long4_weights"]) == 41
        assert len(step0["mm_weights"]) == 41
        assert len(step0["weights"]) == 41
        assert abs(sum(step0["off_weights"].values()) - 1.0) < 1e-6
        assert abs(sum(step0["long4_weights"].values()) - 1.0) < 1e-6
        assert abs(sum(step0["mm_weights"].values()) - 1.0) < 1e-6
        assert abs(sum(step0["weights"].values()) - 1.0) < 1e-6
        print(json.dumps({
            "dry_run": "PASS",
            "c_free_gb": step0["c_free_gb_start"],
            "pool_41_count": len(pool_41_names),
            "active_counts": step0["active_counts"],
            "off_rush_cross_pct": step0["off_rush_cross_pct"],
            "off_macro_pct": step0["off_macro_pct"],
            "l4_three_breakers_pct": step0["l4_three_breakers_pct"],
            "arm_a_present": arm_a_ckpt.is_file(),
            "pfsp_init_path": str(pfsp_init_path),
            "top5_off": sorted(step0["off_weights"].items(), key=lambda kv: kv[1], reverse=True)[:5],
            "top5_l4": sorted(step0["long4_weights"].items(), key=lambda kv: kv[1], reverse=True)[:5],
            "top5_mm": sorted(step0["mm_weights"].items(), key=lambda kv: kv[1], reverse=True)[:5],
            "train_cmd": train_cmd,
        }, indent=2))
        return 0

    _mark_done(log_root, "step0_setup", {"c_free_gb": step0["c_free_gb_start"], "pool_41": 41})

    # =========================================================================
    # STEP 1 — Train checkpoints_phase2_v7/main_s19_search_v7.pt (450u Pure-R1)
    # =========================================================================
    train_meta_path = log_root / "train_meta.json"
    train_meta: Dict[str, Any] = json.loads(train_meta_path.read_text(encoding="utf-8")) if train_meta_path.is_file() else {}
    if not _done_marker(log_root, "step1_train").is_file() or not main_v7_release.is_file():
        _log("=== STEP 1: Training main_s19_search_v7 (450u Pure-R1, mode=35, max_ticks=42000, Search v7 + Regime-Scoped PFSP pool_41) ===", campaign_log)
        t_wall = _run_cmd(train_cmd, label="train:main_s19_search_v7")
        src_final = train_dir / "ckpt_u450.pt"
        if not src_final.is_file():
            src_final = train_dir / "latest.pt"
        if not src_final.is_file():
            raise FileNotFoundError(f"Expected final checkpoint missing in {train_dir}")
        shutil.copy2(src_final, main_v7_release)
        train_meta["main_s19_search_v7"] = {
            "updates": 450,
            "wall_s": t_wall,
            "completed_utc": _utc_now(),
            "init_ckpt": V6_CKPT_REL,
            "source_ckpt": str(src_final),
            "release_ckpt": str(main_v7_release),
            "log_file": str(train_log),
            "metrics_jsonl": str(train_dir / "train_metrics.jsonl"),
        }
        _write_json_atomic(train_meta_path, train_meta)
        _mark_done(log_root, "step1_train", {"wall_s": t_wall, "release_ckpt": str(main_v7_release)})

    search_telem = parse_search_v7_telemetry(
        train_log,
        active_sets=active_sets,
        metrics_jsonl=(train_dir / "train_metrics.jsonl"),
    )
    train_meta.setdefault("main_s19_search_v7", {})["search_telemetry"] = search_telem
    train_meta["main_s19_search_v7"]["nan_lines"] = search_telem["nan_lines"]
    train_meta["main_s19_search_v7"]["masked_regime_violations"] = search_telem["masked_regime_violations"]
    _write_json_atomic(train_meta_path, train_meta)
    _log(
        f"Step 1 complete: wall={train_meta['main_s19_search_v7'].get('wall_s')}s | "
        f"PFSP headers={search_telem.get('pfsp_regime_headers')} | "
        f"PFSP rotations={search_telem.get('pfsp_rotations_by_regime')} "
        f"unique={search_telem.get('pfsp_unique_counts_by_regime')} "
        f"masked_violations={search_telem['masked_regime_violations']} | "
        f"search_rounds={search_telem['count']} | "
        f"roots(sp={search_telem.get('mean_sp_roots')}, pfsp={search_telem.get('mean_pfsp_roots')} "
        f"[off={search_telem.get('mean_pfsp_off_roots')}, l4={search_telem.get('mean_pfsp_l4_roots')}, "
        f"mm={search_telem.get('mean_pfsp_mm_roots')}]) | "
        f"Q_spread={search_telem.get('q_spread_mean_avg')} (max {search_telem.get('q_spread_max_overall')}) | "
        f"KL={search_telem.get('kl_before_avg')}->{search_telem.get('kl_after_avg')} | "
        f"PtrKL={search_telem.get('ptr_kl_before_avg')}->{search_telem.get('ptr_kl_after_avg')} | "
        f"n_ptr_targets={search_telem.get('n_ptr_targets_total')} (mean {search_telem.get('n_ptr_targets_mean')}) | "
        f"unique_maps={search_telem.get('mean_unique_maps')} | NaNs={search_telem['nan_lines']} | "
        f"pure_r1_tail={search_telem.get('pure_r1_tail_u250_450')}",
        campaign_log,
    )
    if search_telem["nan_lines"] != 0:
        raise RuntimeError(f"Non-zero NaN lines ({search_telem['nan_lines']}) detected in {train_log}!")
    if search_telem["masked_regime_violations"] != 0:
        raise RuntimeError(
            f"Masked-regime PFSP rotation violation(s) detected: "
            f"{search_telem['masked_regime_violation_samples']}"
        )

    # =========================================================================
    # STEP 2 — Direct Mirrored H2H Superiority
    # =========================================================================
    direct_h2h_path = log_root / "direct_h2h.json"
    if _done_marker(log_root, "step2_direct_h2h").is_file() and direct_h2h_path.is_file():
        direct_h2h = json.loads(direct_h2h_path.read_text(encoding="utf-8"))
    else:
        _log("=== STEP 2: Direct Mirrored H2H (vs main_s18_v6, main_s17_v5, main_s16_v4, main_s15_v3, Arm A u422) ===", campaign_log)
        direct_pairs: List[Dict[str, Any]] = [
            # vs main_s18_search_v6
            {"label": "v7_vs_v6_mm24", "ckpt_a": str(main_v7_release), "ckpt_b": str(v6_ckpt), "map_paths": list(unique_paths), "n_games": 240, "batch_size": 120, "max_ticks": 28000, "seed": SEED_V7 + 101},
            {"label": "v7_vs_v6_off", "ckpt_a": str(main_v7_release), "ckpt_b": str(v6_ckpt), "map_paths": list(offside_map), "n_games": 200, "batch_size": 100, "max_ticks": 28000, "seed": SEED_V7 + 102},
            {"label": "v7_vs_v6_ood25", "ckpt_a": str(main_v7_release), "ckpt_b": str(v6_ckpt), "map_paths": list(ood25_paths), "n_games": 250, "batch_size": 125, "max_ticks": 28000, "seed": SEED_V7 + 103},
            {"label": "v7_vs_v6_long4_42k_r1", "ckpt_a": str(main_v7_release), "ckpt_b": str(v6_ckpt), "map_paths": list(long4_paths), "n_games": 200, "batch_size": 100, "max_ticks": 42000, "seed": SEED_V7 + 104},
            # vs main_s17_search_v5
            {"label": "v7_vs_v5_mm24", "ckpt_a": str(main_v7_release), "ckpt_b": str(v5_ckpt), "map_paths": list(unique_paths), "n_games": 240, "batch_size": 120, "max_ticks": 28000, "seed": SEED_V7 + 111},
            {"label": "v7_vs_v5_off", "ckpt_a": str(main_v7_release), "ckpt_b": str(v5_ckpt), "map_paths": list(offside_map), "n_games": 200, "batch_size": 100, "max_ticks": 28000, "seed": SEED_V7 + 112},
            {"label": "v7_vs_v5_ood25", "ckpt_a": str(main_v7_release), "ckpt_b": str(v5_ckpt), "map_paths": list(ood25_paths), "n_games": 250, "batch_size": 125, "max_ticks": 28000, "seed": SEED_V7 + 113},
            {"label": "v7_vs_v5_long4_42k_r1", "ckpt_a": str(main_v7_release), "ckpt_b": str(v5_ckpt), "map_paths": list(long4_paths), "n_games": 200, "batch_size": 100, "max_ticks": 42000, "seed": SEED_V7 + 114},
            # vs main_s16_search_v4
            {"label": "v7_vs_v4_mm24", "ckpt_a": str(main_v7_release), "ckpt_b": str(v4_ckpt), "map_paths": list(unique_paths), "n_games": 240, "batch_size": 120, "max_ticks": 28000, "seed": SEED_V7 + 121},
            {"label": "v7_vs_v4_off", "ckpt_a": str(main_v7_release), "ckpt_b": str(v4_ckpt), "map_paths": list(offside_map), "n_games": 200, "batch_size": 100, "max_ticks": 28000, "seed": SEED_V7 + 122},
            {"label": "v7_vs_v4_ood25", "ckpt_a": str(main_v7_release), "ckpt_b": str(v4_ckpt), "map_paths": list(ood25_paths), "n_games": 250, "batch_size": 125, "max_ticks": 28000, "seed": SEED_V7 + 123},
            {"label": "v7_vs_v4_long4_42k_r1", "ckpt_a": str(main_v7_release), "ckpt_b": str(v4_ckpt), "map_paths": list(long4_paths), "n_games": 200, "batch_size": 100, "max_ticks": 42000, "seed": SEED_V7 + 124},
            # vs main_s15_search_v3
            {"label": "v7_vs_v3_mm24", "ckpt_a": str(main_v7_release), "ckpt_b": str(v3_ckpt), "map_paths": list(unique_paths), "n_games": 120, "batch_size": 120, "max_ticks": 28000, "seed": SEED_V7 + 131},
            {"label": "v7_vs_v3_off", "ckpt_a": str(main_v7_release), "ckpt_b": str(v3_ckpt), "map_paths": list(offside_map), "n_games": 100, "batch_size": 100, "max_ticks": 28000, "seed": SEED_V7 + 132},
        ]
        if arm_a_ckpt.is_file():
            direct_pairs.extend([
                {"label": "v7_vs_arm_a_mm24", "ckpt_a": str(main_v7_release), "ckpt_b": str(arm_a_ckpt), "map_paths": list(unique_paths), "n_games": 120, "batch_size": 120, "max_ticks": 28000, "seed": SEED_V7 + 133},
                {"label": "v7_vs_arm_a_off", "ckpt_a": str(main_v7_release), "ckpt_b": str(arm_a_ckpt), "map_paths": list(offside_map), "n_games": 100, "batch_size": 100, "max_ticks": 28000, "seed": SEED_V7 + 134},
            ])
        fork_pairs = [
            {
                "label": "v7_vs_v6_long4_42k_forks",
                "ckpt_a": str(main_v7_release),
                "ckpt_b": str(v6_ckpt),
                "archive": str(long4_arch),
                "snaps_per_map": 20,  # 20 x 4 maps x 2 seats = 160g
                "max_ticks": 42000,
                "seed": SEED_V7 + 109,
            },
            {
                "label": "v7_vs_v5_long4_42k_forks",
                "ckpt_a": str(main_v7_release),
                "ckpt_b": str(v5_ckpt),
                "archive": str(long4_arch),
                "snaps_per_map": 20,  # 20 x 4 maps x 2 seats = 160g
                "max_ticks": 42000,
                "seed": SEED_V7 + 119,
            },
            {
                "label": "v7_vs_v4_long4_42k_forks",
                "ckpt_a": str(main_v7_release),
                "ckpt_b": str(v4_ckpt),
                "archive": str(long4_arch),
                "snaps_per_map": 20,  # 20 x 4 maps x 2 seats = 160g
                "max_ticks": 42000,
                "seed": SEED_V7 + 129,
            },
        ]
        res_p, res_f = run_h2h_chunked(
            direct_pairs, work_dir=log_root / "h2h", tag="direct_v7",
            fork_h2h_pairs=fork_pairs, data_dir=args.data_dir, log_file=campaign_log,
        )
        direct_h2h = {**res_p, **res_f}
        _write_json_atomic(direct_h2h_path, direct_h2h)
        _mark_done(log_root, "step2_direct_h2h", {"keys": list(direct_h2h.keys())})

    _log(
        f"Step 2 Direct H2H: "
        f"vs v6 [mm24={direct_h2h['v7_vs_v6_mm24']['wr_pct']:.2f}% off={direct_h2h['v7_vs_v6_off']['wr_pct']:.2f}% "
        f"ood25={direct_h2h['v7_vs_v6_ood25']['wr_pct']:.2f}% L4_R1={direct_h2h['v7_vs_v6_long4_42k_r1']['wr_pct']:.2f}% "
        f"L4_Fk={direct_h2h['v7_vs_v6_long4_42k_forks']['wr_pct']:.2f}%] | "
        f"vs v5 [mm24={direct_h2h['v7_vs_v5_mm24']['wr_pct']:.2f}% off={direct_h2h['v7_vs_v5_off']['wr_pct']:.2f}% "
        f"ood25={direct_h2h['v7_vs_v5_ood25']['wr_pct']:.2f}% L4_R1={direct_h2h['v7_vs_v5_long4_42k_r1']['wr_pct']:.2f}% "
        f"L4_Fk={direct_h2h['v7_vs_v5_long4_42k_forks']['wr_pct']:.2f}%] | "
        f"vs v4 [mm24={direct_h2h['v7_vs_v4_mm24']['wr_pct']:.2f}% off={direct_h2h['v7_vs_v4_off']['wr_pct']:.2f}% "
        f"ood25={direct_h2h['v7_vs_v4_ood25']['wr_pct']:.2f}% L4_R1={direct_h2h['v7_vs_v4_long4_42k_r1']['wr_pct']:.2f}% "
        f"L4_Fk={direct_h2h['v7_vs_v4_long4_42k_forks']['wr_pct']:.2f}%] | "
        f"vs v3 [mm24={direct_h2h['v7_vs_v3_mm24']['wr_pct']:.2f}% off={direct_h2h['v7_vs_v3_off']['wr_pct']:.2f}%] | "
        f"vs ArmA [mm24={direct_h2h.get('v7_vs_arm_a_mm24', {}).get('wr_pct', -1):.2f}% "
        f"off={direct_h2h.get('v7_vs_arm_a_off', {}).get('wr_pct', -1):.2f}%]",
        campaign_log,
    )

    # =========================================================================
    # STEP 3 — Core Benchmarks (TRAIN_R14 + OOD25 + Offside Full 9,800g)
    # =========================================================================
    mm_json_path = log_root / "eval_multimap_search_v7.json"
    if not _done_marker(log_root, "step3a_multimap").is_file() or not mm_json_path.is_file():
        _log("=== STEP 3A: TRAIN_R14 + OOD25 (--ood-games 50, --max-ticks 28000) ===", campaign_log)
        _run_cmd(
            [
                PY_EXE, str(REPO_ROOT / "scripts" / "eval_r14_multimap_suite.py"),
                "--ckpts", f"main_s19_search_v7={main_v7_release}",
                "--suites", "train_r14,ood25",
                "--ood-games", "50",
                "--batch-size", "128",
                "--max-ticks", "28000",
                "--data-dir", args.data_dir,
                "--seed", str(SEED_V7 + 201),
                "--out-json", str(mm_json_path),
                "--out-md", str(log_root / "eval_multimap_search_v7.md"),
            ],
            log_path=log_root / "eval_multimap_search_v7.log",
            label="multimap:main_s19_search_v7",
        )
        _mark_done(log_root, "step3a_multimap", {"out_json": str(mm_json_path)})

    mm_raw = json.loads(mm_json_path.read_text(encoding="utf-8"))
    mm_summary = summarize_multimap_eval(mm_raw)
    ood_per_map = ((((mm_raw.get("subjects") or [{}])[0]).get("suites") or {}).get("ood25") or {}).get("per_map") or {}
    indoor_pools_wr = float(((ood_per_map.get("indoor_pools") or {}).get("combined") or {}).get("wr_pct", 0.0))
    wizard_keep_wr = float(((ood_per_map.get("wizard_s_keep") or {}).get("combined") or {}).get("wr_pct", 0.0))
    the_rift_wr = float(((ood_per_map.get("the_rift") or {}).get("combined") or {}).get("wr_pct", 0.0))
    mm_summary["indoor_pools_wr"] = indoor_pools_wr
    mm_summary["wizard_s_keep_wr"] = wizard_keep_wr
    mm_summary["the_rift_wr"] = the_rift_wr
    _log(
        f"Step 3A MultiMap: TRAIN_R14={mm_summary['train_r14_mean_wr']:.2f}% "
        f"(worst {mm_summary['train_r14_worst_map']} {mm_summary['train_r14_worst_wr']:.1f}%) | "
        f"OOD25={mm_summary['ood25_mean_wr']:.2f}% (OOD9={mm_summary['ood9_mean_wr']:.2f}%, "
        f"indoor_pools={indoor_pools_wr:.1f}%, wizard_s_keep={wizard_keep_wr:.1f}%, the_rift={the_rift_wr:.1f}%)",
        campaign_log,
    )

    off_json_path = log_root / "eval_offside_full_search_v7.json"
    if not _done_marker(log_root, "step3b_offside_full").is_file() or not off_json_path.is_file():
        _log("=== STEP 3B: Offside Full Acceptance Suite (--tier full, 9,800g, --max-ticks 28000) ===", campaign_log)
        _run_cmd(
            [
                PY_EXE, str(REPO_ROOT / "scripts" / "eval_offside_farm_suite.py"),
                "--ckpt", str(main_v7_release),
                "--tier", "full",
                "--max-ticks", "28000",
                "--data-dir", args.data_dir,
                "--seed", str(SEED_V7 + 301),
                "--out-json", str(off_json_path),
                "--out-md", str(log_root / "eval_offside_full_search_v7.md"),
            ],
            log_path=log_root / "eval_offside_full_search_v7.log",
            label="offside_full:main_s19_search_v7",
        )
        _mark_done(log_root, "step3b_offside_full", {"out_json": str(off_json_path)})

    off_raw = json.loads(off_json_path.read_text(encoding="utf-8"))
    off_summary = _extract_offside_details(off_raw)
    m4_matches = (((off_raw.get("modules") or {}).get("m4_v5_gauntlet") or {}).get("matches") or {})
    m4_by_lbl = {str(m.get("label", m.get("opponent", ""))): m for m in m4_matches} if isinstance(m4_matches, list) else dict(m4_matches)
    tj_rec = m4_by_lbl.get("r17_s3_tempo_jugg") or {}
    off_summary["r17_s3_tempo_jugg_wr"] = float(tj_rec.get("score_pct", tj_rec.get("wr_pct", 0.0)))
    sp_mod = (off_raw.get("modules") or {}).get("m0_selfplay_canary") or (off_raw.get("modules") or {}).get("self_play") or {}
    off_summary["self_play_canary"] = sp_mod
    _log(
        f"Step 3B Offside Full: DfaRef={off_summary['dfa_ref_wr']:.2f}% R13P={off_summary['r13_punisher_wr']:.2f}% "
        f"M2={off_summary['m2_10bot_macro_wr']:.2f}% M4={off_summary['m4_mean_wr']:.2f}% "
        f"(worst {off_summary['m4_worst_member']} {off_summary['m4_worst_wr']:.2f}%) "
        f"M5={off_summary['m5_passed_count']}/3 w01_11={off_summary['w01_11']:.3f}",
        campaign_log,
    )

    # =========================================================================
    # STEP 4A — Full pool_41 Regression + Long-4 42k vs ALL THREE Frozen Breakers
    # =========================================================================
    pool41_path = log_root / "pool41_h2h.json"
    if _done_marker(log_root, "step4a_pool41").is_file() and pool41_path.is_file():
        pool41_h2h = json.loads(pool41_path.read_text(encoding="utf-8"))
    else:
        _log("=== STEP 4A: Full pool_41 H2H (41 Offside, 200g vs top 4 rush/cross, top-14+ MM24 [200g vs audit_s1_main_s18], 200g L4@42k vs ALL THREE frozen L4 breakers) ===", campaign_log)
        off_pairs = []
        for i, nm in enumerate(pool_41_names):
            ng = 200 if nm in TOP_OFFSIDE_200G_OPPS else 100
            off_pairs.append({
                "label": nm,
                "ckpt_a": str(pool_41_dir / f"{nm}.pt"),
                "ckpt_b": str(main_v7_release),
                "map_paths": list(offside_map),
                "n_games": ng,
                "batch_size": 100,
                "max_ticks": 28000,
                "seed": SEED_V7 + 400 + i,
            })
        off_res, _ = run_h2h_chunked(
            off_pairs, work_dir=log_root / "h2h", tag="pool41_off", data_dir=args.data_dir, log_file=campaign_log
        )
        off_wrs = {nm: round(float(r["wr_pct"]), 2) for nm, r in off_res.items()}
        top6_off = [nm for nm, _ in sorted(off_wrs.items(), key=lambda kv: kv[1], reverse=True)[:6]]
        mm_targets = [nm for nm in dict.fromkeys(list(TOP_MM_THREATS_MANDATORY) + top6_off) if nm in pool_41_names]
        mm_pairs = [
            {
                "label": nm,
                "ckpt_a": str(pool_41_dir / f"{nm}.pt"),
                "ckpt_b": str(main_v7_release),
                "map_paths": list(unique_paths),
                "n_games": 200 if nm == "audit_s1_main_s18" else 120,
                "batch_size": 100 if nm == "audit_s1_main_s18" else 120,
                "max_ticks": 28000,
                "seed": SEED_V7 + 500 + i,
            }
            for i, nm in enumerate(mm_targets)
        ]
        # 200g mirrored Long-4 @ 42k vs ALL THREE frozen endurance breakers!
        mm_pairs.append({
            "label": "__long4_42k_vs_frozen_redteam_long4_endurance_s18__",
            "ckpt_a": str(pool_41_dir / "redteam_long4_endurance_s18.pt"),
            "ckpt_b": str(main_v7_release),
            "map_paths": list(long4_paths),
            "n_games": 200,
            "batch_size": 100,
            "max_ticks": 42000,
            "seed": SEED_V7 + 597,
        })
        mm_pairs.append({
            "label": "__long4_42k_vs_frozen_redteam_long4_endurance_s17__",
            "ckpt_a": str(pool_41_dir / "redteam_long4_endurance_s17.pt"),
            "ckpt_b": str(main_v7_release),
            "map_paths": list(long4_paths),
            "n_games": 200,
            "batch_size": 100,
            "max_ticks": 42000,
            "seed": SEED_V7 + 598,
        })
        mm_pairs.append({
            "label": "__long4_42k_vs_frozen_long4_endurance__",
            "ckpt_a": str(pool_41_dir / "long4_endurance.pt"),
            "ckpt_b": str(main_v7_release),
            "map_paths": list(long4_paths),
            "n_games": 200,
            "batch_size": 100,
            "max_ticks": 42000,
            "seed": SEED_V7 + 599,
        })
        mm_res_all, _ = run_h2h_chunked(
            mm_pairs, work_dir=log_root / "h2h", tag="pool41_mm_l4", data_dir=args.data_dir, log_file=campaign_log
        )
        l4_vs_frozen_s18 = mm_res_all.pop("__long4_42k_vs_frozen_redteam_long4_endurance_s18__")
        l4_vs_frozen_s17 = mm_res_all.pop("__long4_42k_vs_frozen_redteam_long4_endurance_s17__")
        l4_vs_frozen_s16 = mm_res_all.pop("__long4_42k_vs_frozen_long4_endurance__")
        mm_wrs = {nm: round(float(r["wr_pct"]), 2) for nm, r in mm_res_all.items()}
        worst_off_nm = max(off_wrs, key=lambda k: off_wrs[k])
        worst_mm_nm = max(mm_wrs, key=lambda k: mm_wrs[k]) if mm_wrs else ""
        pool41_h2h = {
            "pool_count": len(pool_41_names),
            "offside_max_wr": float(off_wrs[worst_off_nm]),
            "offside_worst_opp": worst_off_nm,
            "offside_mean_wr": round(sum(off_wrs.values()) / len(off_wrs), 2),
            "offside_wrs": off_wrs,
            "offside_h2h": off_res,
            "mm24_max_wr": float(mm_wrs[worst_mm_nm]) if worst_mm_nm else 0.0,
            "mm24_worst_opp": worst_mm_nm,
            "mm24_targets": mm_targets,
            "mm24_wrs": mm_wrs,
            "mm24_h2h": mm_res_all,
            "long4_42k_vs_frozen_redteam_long4_endurance_s18": l4_vs_frozen_s18,
            "long4_42k_vs_frozen_redteam_long4_endurance_s17": l4_vs_frozen_s17,
            "long4_42k_vs_frozen_long4_endurance": l4_vs_frozen_s16,
        }
        _write_json_atomic(pool41_path, pool41_h2h)
        _mark_done(
            log_root,
            "step4a_pool41",
            {
                "offside_max_wr": pool41_h2h["offside_max_wr"],
                "mm24_max_wr": pool41_h2h["mm24_max_wr"],
                "l4_frozen_s18_wr": l4_vs_frozen_s18["wr_pct"],
                "l4_frozen_s17_wr": l4_vs_frozen_s17["wr_pct"],
                "l4_frozen_s16_wr": l4_vs_frozen_s16["wr_pct"],
            },
        )

    _log(
        f"Step 4A Pool-41: Offside max={pool41_h2h['offside_max_wr']:.2f}% ({pool41_h2h['offside_worst_opp']}), "
        f"redteam_off100_s18={pool41_h2h['offside_wrs'].get('redteam_off100_s3_rush_s18', -1):.2f}%, "
        f"redteam_off100_s17={pool41_h2h['offside_wrs'].get('redteam_off100_s3_rush_s17', -1):.2f}%, "
        f"audit_s2_cross_s17={pool41_h2h['offside_wrs'].get('audit_s2_cross_s17', -1):.2f}%, "
        f"off100_s3_rush={pool41_h2h['offside_wrs'].get('off100_s3_rush', -1):.2f}%, "
        f"mean={pool41_h2h['offside_mean_wr']:.2f}% | "
        f"MM24 max={pool41_h2h['mm24_max_wr']:.2f}% ({pool41_h2h['mm24_worst_opp']}), "
        f"audit_s1_main_s18={pool41_h2h['mm24_wrs'].get('audit_s1_main_s18', -1):.2f}% | "
        f"L4@42k frozen: s18={pool41_h2h['long4_42k_vs_frozen_redteam_long4_endurance_s18']['wr_pct']:.2f}% "
        f"({pool41_h2h['long4_42k_vs_frozen_redteam_long4_endurance_s18']['wdl']}), "
        f"s17={pool41_h2h['long4_42k_vs_frozen_redteam_long4_endurance_s17']['wr_pct']:.2f}% "
        f"({pool41_h2h['long4_42k_vs_frozen_redteam_long4_endurance_s17']['wdl']}), "
        f"s16={pool41_h2h['long4_42k_vs_frozen_long4_endurance']['wr_pct']:.2f}% "
        f"({pool41_h2h['long4_42k_vs_frozen_long4_endurance']['wdl']})",
        campaign_log,
    )

    # =========================================================================
    # STEP 4B — Mechanistic Diagnostics + 160g Long-4 Forks + 192g Pure-R1 Mirror
    # =========================================================================
    diag_ab_path = log_root / "diagnostics_ab.json"
    if not _done_marker(log_root, "step4b_diag_ab").is_file() or not diag_ab_path.is_file():
        _log("=== STEP 4B-1: Offside A_pre20/R7 & Mondrian Critic dV Diagnostics ===", campaign_log)
        diag_job = log_root / "diag_ab_job.json"
        _write_json_atomic(diag_job, {
            "data_dir": args.data_dir,
            "long4_archive": LONG4_ARCHIVE_REL,
            "out_json": str(diag_ab_path),
            "checkpoints": {
                "main_s16_search_v4": str(v4_ckpt),
                "main_s17_search_v5": str(v5_ckpt),
                "main_s18_search_v6": str(v6_ckpt),
                "main_s19_search_v7": str(main_v7_release),
            },
        })
        _run_cmd(
            [PY_EXE, str(REPO_ROOT / "scripts" / "run_phase2_search_ab.py"), "--diag-worker-json", str(diag_job)],
            log_path=log_root / "diagnostics_ab.log",
            label="diagnostics:critic_ab",
        )
        _mark_done(log_root, "step4b_diag_ab", {"out_json": str(diag_ab_path)})
    diagnostics_ab = json.loads(diag_ab_path.read_text(encoding="utf-8"))

    endurance_path = log_root / "endurance_and_ptr_probe.json"
    if not _done_marker(log_root, "step4b_endurance").is_file() or not endurance_path.is_file():
        _log("=== STEP 4B-2: 192g Pure-R1 R35-R45 Mirror + 160g Long-4 Forks (DfaRef & GM) + Mondrian Raw Ptr Probe ===", campaign_log)
        end_job = log_root / "endurance_job.json"
        _write_json_atomic(end_job, {
            "data_dir": args.data_dir,
            "v5_ckpt": str(main_v7_release),
            "long4_archive": str(long4_arch),
            "out_json": str(endurance_path),
            "log_file": str(campaign_log),
        })
        _run_cmd(
            [PY_EXE, str(Path(__file__).resolve()), "--endurance-worker-json", str(end_job)],
            log_path=log_root / "endurance_worker.log",
            label="diagnostics:endurance_and_ptr",
        )
        _mark_done(log_root, "step4b_endurance", {"out_json": str(endurance_path)})
    endurance_probe = json.loads(endurance_path.read_text(encoding="utf-8"))

    # =========================================================================
    # STEP 5A — Standard 3-Seed x 400u mode=28 Exploitability Audit (44 Attackers!)
    # =========================================================================
    target_v7_dir = ckpt_root / "target_main_s19_search_v7"
    target_v7_dir.mkdir(parents=True, exist_ok=True)
    for old in target_v7_dir.glob("*.pt"):
        if old.name != "main_s19_search_v7.pt":
            old.unlink()
    _link_or_copy(main_v7_release, target_v7_dir / "main_s19_search_v7.pt")

    audit_path = log_root / "layer5a_audit_3seed_400u.json"
    if _done_marker(log_root, "step5a_audit").is_file() and audit_path.is_file():
        layer5a_audit = json.loads(audit_path.read_text(encoding="utf-8"))
    else:
        _log("=== STEP 5A: Layer 5A Standard 3-Seed x 400u mode=28 Audit (s1_main, s2_cross, s3_rush) ===", campaign_log)
        audit_specs: Tuple[Tuple[str, Path, bool, int], ...] = (
            ("s1_main", main_v7_release, True, AUDIT_SEEDS_BASE + 0),
            ("s2_cross", cross_init, False, AUDIT_SEEDS_BASE + 1),
            ("s3_rush", rush_init, False, AUDIT_SEEDS_BASE + 2),
        )
        eval_mm_jobs: List[Dict[str, Any]] = []
        iter_paths: Dict[str, Path] = {}
        train_times: Dict[str, float] = {}
        for s_i, (s_nm, s_init, dpq_ltc, s_seed) in enumerate(audit_specs):
            s_dir = ckpt_root / f"audit_{s_nm}"
            s_log = log_root / f"audit_{s_nm}.log"
            best_pt = s_dir / "best.pt"
            if not best_pt.is_file() and not (s_dir / "latest.pt").is_file():
                cmd_s = [
                    PY_EXE, "-m", "rl.train_v5",
                    "--data-dir", args.data_dir,
                    "--map-paths", *list(slot_paths),
                    "--save-dir", str(s_dir),
                    "--run-name", f"p2v7_audit_{s_nm}",
                    "--init-ckpt", str(s_init),
                    "--league-dir", str(target_v7_dir),
                    "--league-frac", "1.0",
                    "--pfsp-mode", "uniform",
                    "--pfsp-k-sim", "1",
                    "--mode", "28",
                    "--updates", "400",
                    "--save-every", "100",
                    "--exploiter-early-stop-wr", "0.0",
                    "--seed", str(s_seed),
                    *BASE_PPO_FLAGS,
                    *EXPLOITER_PPO_FLAGS,
                    "--log-file", str(s_log),
                ]
                if dpq_ltc:
                    cmd_s.extend(["--decoupled-ptr-query", "--legal-target-cond"])
                dt_s = _run_cmd(cmd_s, label=f"audit5a:{s_nm}:400u")
                train_times[s_nm] = dt_s
                _log(f"Audit 5A {s_nm} (400u) trained in {dt_s:.1f}s", campaign_log)
            for u in ITERATES:
                it_p = s_dir / f"ckpt_u{u}.pt"
                if not it_p.is_file() and u == 400:
                    it_p = s_dir / "latest.pt"
                if not it_p.is_file():
                    raise FileNotFoundError(f"Missing audit iterate for {s_nm}: {it_p}")
                lbl = f"{s_nm}:u{u}"
                iter_paths[lbl] = it_p
                eval_mm_jobs.append({
                    "label": lbl,
                    "ckpt_a": str(it_p),
                    "ckpt_b": str(main_v7_release),
                    "map_paths": list(unique_paths),
                    "n_games": 200,
                    "batch_size": 100,
                    "max_ticks": 28000,
                    "seed": SEED_V7 + 2000 + s_i * 100 + (u // 100),
                })

        mm_h2h, _ = run_h2h_chunked(
            eval_mm_jobs, work_dir=log_root / "h2h", tag="audit5a_mm24", data_dir=args.data_dir, log_file=campaign_log
        )
        per_seed: Dict[str, Dict[str, Any]] = {}
        fresh_mm_wrs: Dict[str, Dict[str, float]] = {}
        off_jobs: List[Dict[str, Any]] = []
        for s_i, (s_nm, _, _, _) in enumerate(audit_specs):
            it_map = {f"u{u}": mm_h2h[f"{s_nm}:u{u}"] for u in ITERATES}
            fresh_mm_wrs[s_nm] = {k: round(float(v["wr_pct"]), 2) for k, v in it_map.items()}
            best_it = max(it_map, key=lambda k: float(it_map[k]["wr_pct"]))
            best_src = iter_paths[f"{s_nm}:{best_it}"]
            best_keep = ckpt_root / f"audit_{s_nm}" / "best.pt"
            shutil.copy2(best_src, best_keep)
            per_seed[s_nm] = {
                "iterates_mm24": it_map,
                "best_iterate": best_it,
                "best_ckpt": str(best_keep),
                "best_mm24_wr": round(float(it_map[best_it]["wr_pct"]), 2),
                "best_mm24_wdl": str(it_map[best_it]["wdl"]),
                "best_mm24_paired_ci95": it_map[best_it]["paired_ci95_pct"],
                "best_mm24_wilson_ci95": it_map[best_it]["wilson_ci95_pct"],
                "best_mm24_skew_pp": float(it_map[best_it]["seat_skew_pp"]),
                "best_mm24_avg_round": float(it_map[best_it]["avg_round"]),
                "train_wall_s": train_times.get(s_nm, 0.0),
                "train_curve": _parse_train_curve(log_root / f"audit_{s_nm}.log"),
            }
            off_jobs.append({
                "label": s_nm,
                "ckpt_a": str(best_keep),
                "ckpt_b": str(main_v7_release),
                "map_paths": list(offside_map),
                "n_games": 200,
                "batch_size": 100,
                "max_ticks": 28000,
                "seed": SEED_V7 + 2500 + s_i,
            })

        off_h2h, _ = run_h2h_chunked(
            off_jobs, work_dir=log_root / "h2h", tag="audit5a_offside", data_dir=args.data_dir, log_file=campaign_log
        )
        fresh_off_wrs: Dict[str, float] = {}
        for s_nm, r_o in off_h2h.items():
            per_seed[s_nm]["best_offside"] = r_o
            per_seed[s_nm]["best_offside_wr"] = round(float(r_o["wr_pct"]), 2)
            fresh_off_wrs[s_nm] = round(float(r_o["wr_pct"]), 2)

        # Official verdict over ALL 41 + 3 = 44 attackers (exact v5/v6 parity, plus check MM24 pool threats too!)
        combined_known_off_wrs: Dict[str, float] = dict(pool41_h2h["offside_wrs"])
        for s_nm, w_off_f in fresh_off_wrs.items():
            combined_known_off_wrs[f"audit_{s_nm}_s19_offside"] = w_off_f

        official_verdict_68 = evaluate_single_policy_verdict(
            known_pool_attacker_wrs=combined_known_off_wrs,
            fresh_exploiter_wrs=fresh_mm_wrs,
            threshold=68.0,
            policy_name="main_s19_search_v7",
            wr_unit="pct",
            require_known_pool=True,
            min_fresh_seeds=3,
        )
        offside_only_verdict_68 = evaluate_single_policy_verdict(
            known_pool_attacker_wrs=dict(pool41_h2h["offside_wrs"]),
            fresh_exploiter_wrs=fresh_off_wrs,
            threshold=68.0,
            policy_name="main_s19_search_v7_offside",
            wr_unit="pct",
            require_known_pool=True,
            min_fresh_seeds=3,
        )
        mm_bests = [per_seed[s]["best_mm24_wr"] for s, _, _, _ in audit_specs]
        off_bests = [per_seed[s]["best_offside_wr"] for s, _, _, _ in audit_specs]
        layer5a_audit = {
            "updates_per_seed": 400,
            "iterates": [f"u{u}" for u in ITERATES],
            "total_attackers_evaluated": len(pool41_h2h["offside_wrs"]) + len(audit_specs),
            "seeds": per_seed,
            "mm24_worst_wr": round(max(mm_bests), 2),
            "mm24_mean_wr": round(sum(mm_bests) / len(mm_bests), 2),
            "offside_worst_wr": round(max(off_bests), 2),
            "offside_mean_wr": round(sum(off_bests) / len(off_bests), 2),
            "official_verdict_68": official_verdict_68,
            "offside_only_verdict_68": offside_only_verdict_68,
        }
        _write_json_atomic(audit_path, layer5a_audit)
        _mark_done(
            log_root,
            "step5a_audit",
            {"status": official_verdict_68["status"], "eff_worst": official_verdict_68["effective_worst_attacker_wr"]},
        )

    _log(
        f"Step 5A (44 Attackers): 24m worst={layer5a_audit['mm24_worst_wr']:.2f}% (mean {layer5a_audit['mm24_mean_wr']:.2f}%) | "
        f"Offside worst={layer5a_audit['offside_worst_wr']:.2f}% (mean {layer5a_audit['offside_mean_wr']:.2f}%) | "
        f"Official Verdict (<=68%): {layer5a_audit['official_verdict_68']['status']} "
        f"(eff_worst={layer5a_audit['official_verdict_68']['effective_worst_attacker_wr']:.2f}% via "
        f"{layer5a_audit['official_verdict_68']['effective_worst_attacker_name']})",
        campaign_log,
    )

    # =========================================================================
    # STEP 5B — Hard mode=0 (512/512 Pure vs v7, ZERO Bots!) Specialist Red-Team
    # =========================================================================
    redteam_path = log_root / "layer5b_hard_mode0_redteam.json"
    if _done_marker(log_root, "step5b_redteam").is_file() and redteam_path.is_file():
        layer5b_rt = json.loads(redteam_path.read_text(encoding="utf-8"))
    else:
        _log("=== STEP 5B: Layer 5B Hard mode=0 Specialist Red-Team (off100_s3_rush & long4_endurance, 400u) ===", campaign_log)
        rt_specs = [
            {
                "name": "redteam_off100_s3_rush",
                "map_paths": [OFFSIDE_MAP_REL],
                "max_ticks": 28000,
                "init_ckpt": rush_init,
                "dpq_ltc": False,
                "fork_stages_json": None,
                "seed": REDTEAM_OFF_SEED,
                "eval_maps": list(offside_map),
                "eval_max_ticks": 28000,
                "eval_fork_160g": False,
            },
            {
                "name": "redteam_long4_endurance",
                "map_paths": list(LONG4_MAPS),
                "max_ticks": 42000,
                "init_ckpt": v3_ckpt,
                "dpq_ltc": True,
                "fork_stages_json": rt_fork_path,
                "seed": REDTEAM_L4_SEED,
                "eval_maps": list(long4_paths),
                "eval_max_ticks": 42000,
                "eval_fork_160g": True,
            },
        ]
        rt_results: Dict[str, Any] = {}
        for sp_i, sp in enumerate(rt_specs):
            nm = sp["name"]
            rt_dir = ckpt_root / nm
            rt_log = log_root / f"train_{nm}.log"
            rt_eval_p = log_root / f"eval_{nm}.json"
            best_pt = rt_dir / "best.pt"
            train_wall_s = 0.0
            if not best_pt.is_file() and not (rt_dir / "latest.pt").is_file():
                _log(f"Training Layer 5B `{nm}` (mode=0, 400u, max_ticks={sp['max_ticks']})...", campaign_log)
                cmd = build_redteam_cmd(
                    name=f"v7_{nm}",
                    map_paths=sp["map_paths"],
                    max_ticks=sp["max_ticks"],
                    init_ckpt=sp["init_ckpt"],
                    target_dir=target_v7_dir,
                    save_dir=rt_dir,
                    log_file=rt_log,
                    seed=sp["seed"],
                    dpq_ltc=sp["dpq_ltc"],
                    fork_stages_json=sp["fork_stages_json"],
                    data_dir=args.data_dir,
                )
                train_wall_s = _run_cmd(cmd, label=f"redteam5b:{nm}")
                _log(f"[{nm}] Training finished in {train_wall_s:.1f}s", campaign_log)

            if not rt_eval_p.is_file():
                pairs = []
                iter_paths_rt: Dict[str, Path] = {}
                for u in ITERATES:
                    p_u = rt_dir / f"ckpt_u{u}.pt"
                    if not p_u.is_file() and u == 400 and (rt_dir / "latest.pt").is_file():
                        p_u = rt_dir / "latest.pt"
                    if not p_u.is_file():
                        raise FileNotFoundError(f"Missing iterate checkpoint for {nm}: {p_u}")
                    iter_paths_rt[f"u{u}"] = p_u
                    pairs.append({
                        "label": f"{nm}:u{u}",
                        "ckpt_a": str(p_u),
                        "ckpt_b": str(main_v7_release),
                        "map_paths": list(sp["eval_maps"]),
                        "n_games": 200,
                        "batch_size": 100,
                        "max_ticks": int(sp["eval_max_ticks"]),
                        "seed": SEED_V7 + 3000 + sp_i * 100 + (u // 100),
                    })
                h2h_rt, _ = run_h2h_chunked(
                    pairs, work_dir=log_root / "h2h", tag=f"rt5b_{nm}", data_dir=args.data_dir, log_file=campaign_log
                )
                iter_map = {f"u{u}": h2h_rt[f"{nm}:u{u}"] for u in ITERATES}
                best_it = max(iter_map, key=lambda k: float(iter_map[k]["wr_pct"]))
                shutil.copy2(iter_paths_rt[best_it], best_pt)
                _log(
                    f"[{nm}] Iterates: "
                    + " | ".join(f"{k}={iter_map[k]['wr_pct']:.2f}% ({iter_map[k]['wdl']})" for k in iter_map)
                    + f" -> BEST={best_it} ({iter_map[best_it]['wr_pct']:.2f}%)",
                    campaign_log,
                )

                fork_160_res = None
                if sp["eval_fork_160g"]:
                    _, f_res = run_h2h_chunked(
                        [],
                        work_dir=log_root / "h2h",
                        tag=f"rt5b_{nm}_forks160",
                        fork_h2h_pairs=[{
                            "label": f"{nm}_{best_it}_long4_forks_160g",
                            "ckpt_a": str(best_pt),
                            "ckpt_b": str(main_v7_release),
                            "archive": str(long4_arch),
                            "snaps_per_map": 20,
                            "max_ticks": 42000,
                            "seed": SEED_V7 + 3500,
                        }],
                        data_dir=args.data_dir,
                        log_file=campaign_log,
                    )
                    fork_160_res = f_res[f"{nm}_{best_it}_long4_forks_160g"]
                    _log(
                        f"[{nm}] 160g Long-4 Forks ({best_it} vs v7): WR={fork_160_res['wr_pct']:.2f}% "
                        f"({fork_160_res['wdl']}, paired CI {fork_160_res['paired_ci95_pct']}, skew={fork_160_res['seat_skew_pp']}pp) "
                        f"avgR={fork_160_res['avg_round']}",
                        campaign_log,
                    )

                rec: Dict[str, Any] = {
                    "name": nm,
                    "mode": 0,
                    "map_paths": list(sp["map_paths"]),
                    "max_ticks": int(sp["max_ticks"]),
                    "init_ckpt": str(sp["init_ckpt"]),
                    "dpq_ltc": bool(sp["dpq_ltc"]),
                    "seed": int(sp["seed"]),
                    "train_wall_s": train_wall_s,
                    "train_curve": _parse_train_curve(rt_log),
                    "iterates": iter_map,
                    "best_iterate": best_it,
                    "best_ckpt": str(best_pt),
                    "best_wr_pct": float(iter_map[best_it]["wr_pct"]),
                    "best_wdl": str(iter_map[best_it]["wdl"]),
                    "best_paired_ci95_pct": iter_map[best_it]["paired_ci95_pct"],
                    "best_wilson_ci95_pct": iter_map[best_it]["wilson_ci95_pct"],
                    "best_seat_skew_pp": float(iter_map[best_it]["seat_skew_pp"]),
                    "best_avg_round": float(iter_map[best_it]["avg_round"]),
                }
                if fork_160_res is not None:
                    rec["long4_forks_160g"] = fork_160_res
                _write_json_atomic(rt_eval_p, rec)
            rt_results[nm] = json.loads(rt_eval_p.read_text(encoding="utf-8"))

        worst_rt_nm = max(rt_results, key=lambda k: float(rt_results[k]["best_wr_pct"]))
        layer5b_rt = {
            "exploiters": rt_results,
            "worst_r1_redteam_name": worst_rt_nm,
            "worst_r1_redteam_wr_pct": float(rt_results[worst_rt_nm]["best_wr_pct"]),
        }
        _write_json_atomic(redteam_path, layer5b_rt)
        _mark_done(log_root, "step5b_redteam", {"worst_name": worst_rt_nm, "worst_wr": layer5b_rt["worst_r1_redteam_wr_pct"]})

    _log(
        f"Step 5B Hard Red-Team: off100_s3_rush={layer5b_rt['exploiters']['redteam_off100_s3_rush']['best_wr_pct']:.2f}% "
        f"(s16: 71.75%, s17: 87.50%, s18: 74.75%) | "
        f"long4_endurance R1={layer5b_rt['exploiters']['redteam_long4_endurance']['best_wr_pct']:.2f}% "
        f"(s16: 84.00%, s17: 79.00%, s18: 90.00%), "
        f"Forks={layer5b_rt['exploiters']['redteam_long4_endurance']['long4_forks_160g']['wr_pct']:.2f}% "
        f"(s16: 60.31%, s17: 46.88%, s18: 52.50%)",
        campaign_log,
    )

    # =========================================================================
    # STEP 6 — Release Router, 66/66 CPU Verify, Disk Cleanup & Summary
    # =========================================================================
    router_json_path = log_root / "deploy_router_s19_release.json"
    enable_ip_rescue = bool(indoor_pools_wr < 80.0)
    router_meta = export_s19_deploy_router(
        main_v7_ckpt=main_v7_release,
        indoor_pools_rescue_ckpt=main_c11,
        out_path=router_json_path,
        indoor_pools_wr_pct=indoor_pools_wr,
        enable_indoor_pools_rescue=enable_ip_rescue,
        campaign_log=campaign_log,
    )

    verify_v7_path = log_root / "verify_66map_search_v7.json"
    if not _done_marker(log_root, "step6_verify_single").is_file() or not verify_v7_path.is_file():
        _log("=== STEP 6A: 66-Map btdb_live CPU Release Verification (main_s19_search_v7.pt) ===", campaign_log)
        _run_cmd(
            [
                PY_EXE, str(REPO_ROOT / "scripts" / "verify_btdb_live_release.py"),
                "--v5-ckpt", str(main_v7_release),
                "--ticks-per-map", "10",
                "--out-json", str(verify_v7_path),
            ],
            log_path=log_root / "verify_66map_search_v7.log",
            label="verify_66map:main_s19_search_v7",
            extra_env={"CUDA_VISIBLE_DEVICES": ""},
        )
        _mark_done(log_root, "step6_verify_single", {"out_json": str(verify_v7_path)})
    verify_v7_summary = _pack_verify("main_s19_search_v7", str(main_v7_release), verify_v7_path)

    verify_router_path = log_root / "verify_66map_router_s19.json"
    if not _done_marker(log_root, "step6_verify_router").is_file() or not verify_router_path.is_file():
        _log("=== STEP 6B: 66-Map btdb_live CPU Release Verification (deploy_router_s19_release.json) ===", campaign_log)
        _run_cmd(
            [
                PY_EXE, str(REPO_ROOT / "scripts" / "verify_btdb_live_release.py"),
                "--v5-ensemble-json", str(router_json_path),
                "--ticks-per-map", "10",
                "--out-json", str(verify_router_path),
            ],
            log_path=log_root / "verify_66map_router_s19.log",
            label="verify_66map:router_s19",
            extra_env={"CUDA_VISIBLE_DEVICES": ""},
        )
        _mark_done(log_root, "step6_verify_router", {"out_json": str(verify_router_path)})
    verify_router_summary = _pack_verify("deploy_router_s19_release", str(router_json_path), verify_router_path)

    _log(
        f"Step 6 Verify: single all_passed={verify_v7_summary['all_passed']} (p50={verify_v7_summary['g2_bench_66']['p50_ms']}ms) | "
        f"router all_passed={verify_router_summary['all_passed']} (p50={verify_router_summary['g2_bench_66']['p50_ms']}ms)",
        campaign_log,
    )

    # Disk cleanup: prune intermediates inside main_s19_run, audit_*, redteam_*, target_*
    pruned_files, pruned_bytes = 0, 0
    if not args.skip_prune:
        if target_v7_dir.is_dir():
            for f in target_v7_dir.rglob("*"):
                if f.is_file():
                    pruned_files += 1
                    pruned_bytes += f.stat().st_size
            shutil.rmtree(target_v7_dir, ignore_errors=True)
        if train_dir.is_dir() and main_v7_release.is_file():
            for pat in ("ckpt_u*.pt", "latest.pt"):
                for f in train_dir.glob(pat):
                    pruned_files += 1
                    pruned_bytes += f.stat().st_size
                    f.unlink()
        for sub_pat in ("audit_*", "redteam_*"):
            for sd in sorted(ckpt_root.glob(sub_pat)):
                if sd.is_dir() and (sd / "best.pt").is_file():
                    for pat in ("ckpt_u*.pt", "latest.pt"):
                        for f in sd.glob(pat):
                            pruned_files += 1
                            pruned_bytes += f.stat().st_size
                            f.unlink()

    c_free_end = _c_free_gb()
    total_wall_s = round(time.perf_counter() - t_campaign_start, 2)

    summary: Dict[str, Any] = {
        "schema": "v5_phase2_search_v7_graduation_v1",
        "timestamp_utc": _utc_now(),
        "total_wall_s": total_wall_s,
        "seed": SEED_V7,
        "init_ckpt": V6_CKPT_REL,
        "release_ckpt": "checkpoints_phase2_v7/main_s19_search_v7.pt",
        "step0_setup": {
            "c_free_gb_start": step0["c_free_gb_start"],
            "pool_41_count": len(pool_41_names),
            "pool_41_names": pool_41_names,
            "ood25_leakage": len(step0["leak_audit"]["offending_slugs"]),
            "pfsp_init_path": str(pfsp_init_path),
            "active_counts": step0["active_counts"],
            "off_rush_cross_pct": step0["off_rush_cross_pct"],
            "off_macro_pct": step0["off_macro_pct"],
            "l4_three_breakers_pct": step0["l4_three_breakers_pct"],
            "off_weights": step0["off_weights"],
            "long4_weights": step0["long4_weights"],
            "mm_weights": step0["mm_weights"],
        },
        "training": train_meta,
        "direct_h2h": direct_h2h,
        "multimap_eval": {"main_s19_search_v7": mm_summary},
        "offside_eval": {"main_s19_search_v7": off_summary},
        "pool41_h2h": pool41_h2h,
        "diagnostics_ab": diagnostics_ab,
        "endurance_and_ptr_probe": endurance_probe,
        "layer5a_audit_3seed_400u": layer5a_audit,
        "layer5b_hard_mode0_redteam": layer5b_rt,
        "verify_66map_search_v7": verify_v7_summary,
        "deploy_router_s19": {
            "json_path": str(router_json_path),
            "indoor_pools_rescue_enabled": enable_ip_rescue,
            "dedup_checkpoint_count": router_meta["dedup_checkpoint_count"],
            "cpu_route_switch_smoke": router_meta.get("cpu_route_switch_smoke"),
            "verify_66map": verify_router_summary,
        },
        "disk_hygiene": {
            "pruned_files": pruned_files,
            "pruned_gb": round(pruned_bytes / (1024 ** 3), 3),
            "c_drive_free_gb_start": step0["c_free_gb_start"],
            "c_drive_free_gb_end": c_free_end,
        },
    }
    summary["graduation_scorecard"] = evaluate_dual_layer_scorecard(summary)

    summary_path = log_root / "summary.json"
    _write_json_atomic(summary_path, summary)
    sc = summary["graduation_scorecard"]
    _log(
        f"=== PHASE-2 SEARCH V7 DUAL-LAYER CERTIFICATION COMPLETE === "
        f"wall={total_wall_s:.1f}s | G1(H2H)={sc['gate1_direct_h2h']['passed']} "
        f"G2A(44-atk)={sc['gate2a_official_44_attacker_verdict']['passed']} "
        f"G2B(HardRT)={sc['gate2b_hard_mode0_redteam']['passed']} "
        f"(dom_s16={sc['gate2b_hard_mode0_redteam']['strictly_dominates_s16']}) "
        f"G3(Core)={sc['gate3_core_benchmarks']['passed']} "
        f"G4(Mech/Live)={sc['gate4_mechanistic_search_live']['passed']} | "
        f"promote_live={sc['promote_btdb_live_default']} | "
        f"Pruned {pruned_files} files ({summary['disk_hygiene']['pruned_gb']:.2f} GB) | "
        f"C: free={c_free_end:.2f} GB -> {summary_path}",
        campaign_log,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
