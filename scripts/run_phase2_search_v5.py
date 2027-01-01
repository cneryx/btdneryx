"""
Phase-2 Search v5 Training & Dual-Layer Certification Orchestrator
(`scripts/run_phase2_search_v5.py`).

Trains `checkpoints_phase2_v5/main_s17_search_v5.pt` (`450u`, `mode=35`, `max_ticks=42000`,
seed `218001`) off `checkpoints_phase2_v4/main_s16_search_v4.pt` with all Search v5 upgrades:
  - Surgical warm-start resets: `--reset-critic-farm-inc-res-only --reset-ace-p2-crater-lift 22.0`
  - 3-Regime Locked PFSP (`pool_22_train`, `offside_slots=3`, `long4_slots=2`, `mm=3`, bespoke
    `pfsp_init_weights_v5.json`, `min_floor=0.01`, `single_cap=0.22`)
  - Search v5 Two-Level Completed-Q & Head-2 Pointer Probing (`--search-every 12`, `16` SP + `8` PFSP
    roots, `max_per_map=2`, `H=144`, `c_scale=0.4`, `ptr_c_scale=0.6`, `distill_steps=3`,
    `--search-probe-ptr`, `--force-macro-probe`)
  - Strictly Long-4 cash-ready fork schedule (`0.12 -> 0.00` over `u0..200`, `250u` pure-R1 tail)

Then runs full Dual-Layer Certification:
  - Step 2: Direct mirrored H2H vs `main_s16_search_v4` (24m 240g, Offside 200g, OOD25 250g,
            Long-4 @ 42k R1 200g, Long-4 @ 42k cash-ready forks 160g), `main_s15_search_v3`
            (24m 120g, Offside 100g), `arm_a_u422` (24m 120g, Offside 100g)
  - Step 3: Core Benchmarks (`TRAIN_R14` + `OOD25` via `eval_r14_multimap_suite.py`,
            `Offside Full` 9,800g via `eval_offside_farm_suite.py --tier full`)
  - Step 4: Full `pool_29_eval` regression (all 29 on Offside, `200g` vs `off100_s3_rush` &
            `audit_s3_rush_s16`, top-10+ on 24m `120g`, `200g` Long-4 @ 42k vs `long4_endurance`)
            + Mechanistic Diagnostics (Offside `A_pre20` & R7 critic `dV_net`, Mondrian 500-snap
            BRF/GZ probs + raw `tower_ptr_logits(verb=P2)` + critic `dV_net`, `160g` Long-4 forks vs
            `DfaReferenceBot` & `GrandmasterDfaBot`, `192g` Pure-R1 R35-R45 Mirror on
            `bloon_circles/vortex/mondrian` with `last_farm_r`, `peak_bank`, `peak_bia`, BRF/GZ/SMFC)
  - Step 5: Dual-Layer Exploitability Audit:
            * Layer 5A: Standard 3-Seed x 400u `mode=28` Audit (`s1_main`, `s2_cross`, `s3_rush`;
              `200g` 24m on `{u100,u200,u300,u400}` + `200g` Offside on best iterate) + official
              `evaluate_single_policy_verdict(..., threshold=68.0)` over all `29 + 3 = 32` attackers
            * Layer 5B: Hard `mode=0` (`512/512` Pure vs v5, ZERO Bots) Specialist Red-Team (`400u`):
              `redteam_off100_s3_rush` (Offside 100%, `28k`, `200g` on `{u100..u400}`) &
              `redteam_long4_endurance` (Long-4, `42k`, `0.20->0.0` forks over `u0..250`,
              `200g` Long-4 R1 on `{u100..u400}` + `160g` Long-4 forks on best iterate)
  - Step 6: `deploy_router_s17_release.json` export, `66/66` CPU `verify_btdb_live_release.py`
            for both single checkpoint & router, disk hygiene pruning intermediates, and
            `logs/phase2_search_v5/summary.json`.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

os.environ.setdefault("RAYON_NUM_THREADS", str(max(1, (os.cpu_count() or 12) - 1)))

import numpy as np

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

PY_EXE = sys.executable

SEED_V5 = 218001
AUDIT_SEEDS_BASE = 218101
REDTEAM_OFF_SEED = 218201
REDTEAM_L4_SEED = 218202

# Source checkpoints & archives
V4_CKPT_REL = "checkpoints_phase2_v4/main_s16_search_v4.pt"
V3_CKPT_REL = "checkpoints_phase2_v3/main_s15_search_v3.pt"
ARM_A_U422_REL = "checkpoints_phase2_ab/arm_a_pure_rl/ckpt_u422.pt"
MAIN_C11_REL = "checkpoints_multimap_league/main_c11.pt"
POOL_24_REL = "checkpoints_phase2_v4/pool_24"

NEW_5_OPPS: Tuple[Tuple[str, str], ...] = (
    ("long4_endurance", "checkpoints_phase2_v4_redteam/long4_endurance/best.pt"),
    ("off100_s3_rush", "checkpoints_phase2_v4_redteam/off100_s3_rush/best.pt"),
    ("main_s16_search_v4_snap", "checkpoints_phase2_v4/main_s16_search_v4.pt"),
    ("audit_s1_main_s16", "checkpoints_phase2_v4/audit_s1_main/best_u400.pt"),
    ("audit_s3_rush_s16", "checkpoints_phase2_v4/audit_s3_rush/best_u400.pt"),
)

DEAD_7_EXCLUDED: Tuple[str, ...] = (
    "farm_s17_wB",
    "offside_s18_rush_defender",
    "audit_s3_rush_c13",
    "farm_s16_wB",
    "offside_s14_jugg_defender",
    "audit_s3_rush_c9",
    "exp_farm18_cross",
)

CROSS_INIT_REL = "checkpoints_offside_farm_s18/exp_farm18_cross/latest.pt"
RUSH_INIT_REL = "checkpoints_offside_farm_s18/offside_s18_rush_defender/ckpt_u500.pt"

LONG4_ARCHIVE_REL = "data/fork_archives/multimap_long4_brf_gz_ready_train.btdbarch"
FIVE_MAP_ARCHIVE_REL = "data/fork_archives/multimap_5map_brf_gz_ready_train.btdbarch"

OFFSIDE_MAP_REL = "data/maps/offside.toml"
LONG4_MAPS: Tuple[str, ...] = (
    "data/maps/vortex.toml",
    "data/maps/mondrian.toml",
    "data/maps/race_track.toml",
    "data/maps/marsh.toml",
)
LONG4_SLUGS: Tuple[str, ...] = ("vortex", "mondrian", "race_track", "marsh")
MIRROR_MAPS: Tuple[str, ...] = (
    "data/maps/bloon_circles.toml",
    "data/maps/vortex.toml",
    "data/maps/mondrian.toml",
)

ITERATES: Tuple[int, ...] = (100, 200, 300, 400)
TOP_MM_THREATS_MANDATORY: Tuple[str, ...] = (
    "long4_endurance",
    "main_s16_search_v4_snap",
    "audit_s1_main_s16",
    "audit_s3_rush_s16",
    "audit_s1_main_s15",
    "audit_s1_main_s14",
    "main_s15_search_v3_snap",
    "arm_b_search_v1",
    "main_s14_search_v2_snap",
    "off100_s3_rush",
)

_SEARCH_V5_RE = re.compile(
    r"\[SEARCH U(?P<upd>\d+)\]\s+B=(?P<B>\d+)\s+"
    r"\(sp_roots=(?P<sp>\d+),\s*pfsp_roots=(?P<pfsp>\d+),\s*unique_maps=(?P<umaps>\d+)\)\s+"
    r"K=(?P<K>\d+)\s+R=(?P<R>\d+)\s+H=(?P<H>\d+)\s+\|\s+"
    r"Q_spread=(?P<q_mean>[-+0-9.eE]+)\s+\(max\s+(?P<q_max>[-+0-9.eE]+)\)\s+\|\s+"
    r"n_ptr_targets=(?P<n_ptr>\d+)\s+\|\s+"
    r"KL\s+(?P<kl_b>[-+0-9.eE]+)->(?P<kl_a>[-+0-9.eE]+)\s+\|\s+"
    r"PtrKL\s+(?P<pkl_b>[-+0-9.eE]+)->(?P<pkl_a>[-+0-9.eE]+)\s+\|\s+"
    r"VF\s+(?P<vf_b>[-+0-9.eE]+)->(?P<vf_a>[-+0-9.eE]+)\s+\((?P<el>[0-9.]+)s\)"
)
_TRAIN_CURVE_RE = re.compile(
    r"\[U\s*(\d+)/\d+\]\s+WR=\s*([0-9.]+)%\s+\(n=(\d+)\)\s+R=\s*([0-9.]+)"
)


def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _log(msg: str, log_file: Optional[Path] = None) -> None:
    line = f"[{_utc_now()}][Phase2SearchV5] {msg}"
    print(line, flush=True)
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with open(log_file, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file():
        try:
            if os.path.samefile(src, dst):
                return
        except OSError:
            pass
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _c_free_gb() -> float:
    return round(shutil.disk_usage(str(REPO_ROOT)).free / (1024 ** 3), 2)


def _run_cmd(
    cmd: Sequence[str],
    *,
    log_path: Optional[Path] = None,
    label: str = "",
    extra_env: Optional[Mapping[str, str]] = None,
) -> float:
    t0 = time.perf_counter()
    env = dict(os.environ)
    if extra_env:
        env.update(extra_env)
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(f"\n[{_utc_now()}] CMD ({label}): {' '.join(cmd)}\n")
            fh.flush()
            proc = subprocess.run(list(cmd), cwd=str(REPO_ROOT), stdout=fh, stderr=subprocess.STDOUT, env=env)
    else:
        proc = subprocess.run(list(cmd), cwd=str(REPO_ROOT), env=env)
    elapsed = round(time.perf_counter() - t0, 2)
    if proc.returncode != 0:
        tail = ""
        if log_path is not None and log_path.is_file():
            tail = "\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-35:])
        raise RuntimeError(f"Command failed ({label}, rc={proc.returncode}): {' '.join(cmd)}\n{tail}")
    return elapsed


def _paired_bootstrap_ci(pair_scores: Sequence[float], *, n_boot: int = 5000, seed: int = 21899) -> Tuple[float, float]:
    arr = np.asarray(pair_scores, dtype=np.float64)
    n = int(arr.size)
    if n < 2:
        m = float(arr.mean()) if n == 1 else 0.5
        return m, m
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_boot), n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def _normalize_weights(pool_names: Sequence[str], overrides: Mapping[str, float], default_w: float = 0.01) -> Dict[str, float]:
    missing = [k for k in overrides if k not in pool_names]
    if missing:
        raise ValueError(f"Weight override keys not in pool_22_train: {missing}")
    raw = {nm: float(overrides.get(nm, default_w)) for nm in pool_names}
    tot = sum(raw.values())
    if tot <= 0.0:
        raise ValueError("Total weight sum must be > 0")
    out = {nm: round(v / tot, 8) for nm, v in raw.items()}
    # Exact 1.0 sum adjustment on max element
    drift = round(1.0 - sum(out.values()), 8)
    if abs(drift) > 0:
        top_k = max(out, key=lambda k: out[k])
        out[top_k] = round(out[top_k] + drift, 8)
    return out


def parse_search_v5_telemetry(train_log: Path, metrics_jsonl: Optional[Path] = None) -> Dict[str, Any]:
    if not train_log.is_file():
        return {"rounds": [], "count": 0, "nan_lines": -1}
    text = train_log.read_text(encoding="utf-8", errors="replace")
    nan_lines = count_nan_lines(train_log)
    rounds: List[Dict[str, Any]] = []
    for line in text.splitlines():
        m = _SEARCH_V5_RE.search(line)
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
        mean_vf_b = sum(r["vf_before"] for r in rounds) / n
        mean_vf_a = sum(r["vf_after"] for r in rounds) / n
        tot_s = sum(r["elapsed_s"] for r in rounds)
        out.update({
            "first_upd": rounds[0]["upd"],
            "last_upd": rounds[-1]["upd"],
            "mean_sp_roots": round(sum(r["sp_roots"] for r in rounds) / n, 2),
            "mean_pfsp_roots": round(sum(r["pfsp_roots"] for r in rounds) / n, 2),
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

    # Parse pure-R1 tail metrics (u250..450) from train_metrics.jsonl
    pure_r1_tail: Dict[str, Any] = {}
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
        tail_recs = [r for r in recs if 250 <= int(r.get("update", r.get("upd", 0))) <= 450]
        if tail_recs:
            def _agg(k: str) -> Dict[str, float]:
                vals = [float(r.get(k, 0.0) or 0.0) for r in tail_recs]
                return {
                    "mean": round(sum(vals) / len(vals), 3),
                    "max": round(max(vals), 3),
                    "last": round(vals[-1], 3),
                }
            pure_r1_tail = {
                "n_logged_updates": len(tail_recs),
                "upd_range": [
                    int(tail_recs[0].get("update", tail_recs[0].get("upd", 0))),
                    int(tail_recs[-1].get("update", tail_recs[-1].get("upd", 0))),
                ],
                "fork_prob_max": max(float(r.get("fork_prob", 0.0) or 0.0) for r in tail_recs),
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
    out["pure_r1_tail_u250_450"] = pure_r1_tail
    return out


def _parse_train_curve(log_path: Path) -> Dict[str, Any]:
    if not log_path.is_file():
        return {"points": [], "nan_lines": -1}
    txt = log_path.read_text(encoding="utf-8", errors="replace")
    pts: List[Dict[str, Any]] = []
    for ln in txt.splitlines():
        m = _TRAIN_CURVE_RE.search(ln)
        if m:
            pts.append({
                "upd": int(m.group(1)),
                "wr_pct": float(m.group(2)),
                "ep": int(m.group(3)),
                "avg_r": float(m.group(4)),
            })
    sample = [p for p in pts if p["upd"] in (20, 50, 100, 150, 200, 250, 300, 350, 400)]
    peak = max(pts, key=lambda p: p["wr_pct"]) if pts else None
    return {
        "final_upd": pts[-1]["upd"] if pts else 0,
        "final_train_wr_pct": pts[-1]["wr_pct"] if pts else 0.0,
        "final_train_avg_r": pts[-1]["avg_r"] if pts else 0.0,
        "peak_train_wr_pct": peak["wr_pct"] if peak else 0.0,
        "peak_train_wr_upd": peak["upd"] if peak else 0,
        "sample": sample,
        "nan_lines": count_nan_lines(log_path),
    }


# =============================================================================
# STEP 0: Assemble pool_29_eval, pool_22_train, PFSP Priors & Long-4 Fork JSON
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

    pool_24_dir = REPO_ROOT / POOL_24_REL
    src_24 = sorted(pool_24_dir.glob("*.pt"))
    if len(src_24) != 24:
        raise RuntimeError(f"Expected 24 .pt files in {pool_24_dir}, found {len(src_24)}")

    entries_29: Dict[str, Path] = {p.stem: p for p in src_24}
    for nm, rel in NEW_5_OPPS:
        src = REPO_ROOT / rel
        if not src.is_file():
            raise FileNotFoundError(f"Missing new opponent for pool_29_eval ({nm}): {src}")
        entries_29[nm] = src
    if len(entries_29) != 29:
        raise RuntimeError(f"Expected exactly 29 opponents in pool_29_eval, got {len(entries_29)}")

    pool_29_dir = ckpt_root / "pool_29_eval"
    pool_29_dir.mkdir(parents=True, exist_ok=True)
    wanted_29 = {f"{nm}.pt" for nm in entries_29}
    for old in pool_29_dir.glob("*.pt"):
        if old.name not in wanted_29:
            old.unlink()
    for nm, src in sorted(entries_29.items()):
        _link_or_copy(src, pool_29_dir / f"{nm}.pt")
    pool_29_names = sorted(entries_29.keys())

    # pool_22_train = pool_29_eval excluding DEAD_7_EXCLUDED
    dead_set = set(DEAD_7_EXCLUDED)
    missing_dead = sorted(dead_set - set(pool_29_names))
    if missing_dead:
        raise RuntimeError(f"Expected excluded opponent(s) missing from pool_29_eval: {missing_dead}")
    pool_22_names = sorted(nm for nm in pool_29_names if nm not in dead_set)
    if len(pool_22_names) != 22:
        raise RuntimeError(f"Expected exactly 22 opponents in pool_22_train, got {len(pool_22_names)}")

    pool_22_dir = ckpt_root / "pool_22_train"
    pool_22_dir.mkdir(parents=True, exist_ok=True)
    wanted_22 = {f"{nm}.pt" for nm in pool_22_names}
    for old in pool_22_dir.glob("*.pt"):
        if old.name not in wanted_22:
            old.unlink()
    for nm in pool_22_names:
        _link_or_copy(pool_29_dir / f"{nm}.pt", pool_22_dir / f"{nm}.pt")

    # PFSP regime init weights JSON (matches rl/train_v5.py --pfsp-init-weights-json exact keys)
    w_off = _normalize_weights(
        pool_22_names,
        {
            "off100_s3_rush": 0.22,
            "audit_s3_rush_s16": 0.14,
            "main_s15_search_v3_snap": 0.12,
            "audit_s1_main_s14": 0.10,
            "main_s16_search_v4_snap": 0.08,
            "audit_s1_main_s15": 0.06,
            "exp_farm18_self": 0.06,
            "audit_s3_rush_s15": 0.05,
            "farm_s18_counter": 0.04,
            "audit_s3_rush_s14": 0.03,
        },
        default_w=0.01,
    )
    w_l4 = _normalize_weights(
        pool_22_names,
        {
            "long4_endurance": 0.28,
            "main_s16_search_v4_snap": 0.16,
            "audit_s1_main_s16": 0.14,
            "audit_s1_main_s15": 0.10,
            "audit_s1_main_s14": 0.08,
            "arm_b_search_v1": 0.08,
            "main_s15_search_v3_snap": 0.06,
        },
        default_w=0.01,
    )
    w_mm = _normalize_weights(
        pool_22_names,
        {
            "audit_s1_main_s16": 0.18,
            "audit_s1_main_s15": 0.14,
            "long4_endurance": 0.12,
            "main_s16_search_v4_snap": 0.10,
            "arm_b_search_v1": 0.10,
            "audit_s3_rush_s16": 0.08,
            "main_s14_search_v2_snap": 0.08,
            "audit_s1_main_s14": 0.08,
        },
        default_w=0.01,
    )
    w_pooled = _normalize_weights(
        pool_22_names,
        {nm: (w_off[nm] + w_l4[nm] + w_mm[nm]) / 3.0 for nm in pool_22_names},
        default_w=0.01,
    )

    pfsp_init_path = log_root / "pfsp_init_weights_v5.json"
    _write_json_atomic(
        pfsp_init_path,
        {
            "schema": "v5_pfsp_init_weights_v1",
            "created_utc": _utc_now(),
            "pool_count": len(pool_22_names),
            "pool_names": pool_22_names,
            "weights": w_pooled,
            "weights_off": w_off,
            "weights_l4": w_l4,
            "weights_mm": w_mm,
        },
    )

    # Strictly Long-4 cash-ready fork stages JSON (0.12 -> 0.00 over u0..200, 0.00 pure-R1 u200..450)
    long4_arch = REPO_ROOT / LONG4_ARCHIVE_REL
    if not long4_arch.is_file():
        raise FileNotFoundError(f"Missing Long-4 fork archive: {long4_arch}")
    fork_v5_path = log_root / "fork_stages_search_v5_long4.json"
    _write_json_atomic(
        fork_v5_path,
        {
            "schema": "v5_fork_stages_v1",
            "description": (
                "Phase-2 Search v5 strictly Long-4 BRF/GZ fork curriculum: linear anneal 0.12 -> 0.00 "
                "over u0..200 using ONLY multimap_long4_brf_gz_ready_train.btdbarch (zero Offside "
                "contamination, zero OOD25), followed by 250 consecutive pure-R1 updates (u200..450)."
            ),
            "stages": [
                {
                    "name": "search_v5_long4_anneal_12_to_0",
                    "start_upd": 0,
                    "end_upd": 200,
                    "schedule": "linear",
                    "prob_start": 0.12,
                    "prob_end": 0.0,
                    "archives": [{"path": LONG4_ARCHIVE_REL, "weight": 1.0}],
                },
                {
                    "name": "search_v5_pure_r1_tail",
                    "start_upd": 200,
                    "end_upd": 450,
                    "schedule": "linear",
                    "prob_start": 0.0,
                    "prob_end": 0.0,
                    "archives": [{"path": LONG4_ARCHIVE_REL, "weight": 1.0}],
                },
            ],
        },
    )

    # Also write Red-Team Long-4 endurance fork stages JSON (exact Phase-A parity: 0.20 -> 0.0 over u0..250)
    rt_fork_path = log_root / "fork_stages_redteam_long4.json"
    _write_json_atomic(
        rt_fork_path,
        {
            "schema": "v5_fork_stages_v1",
            "description": (
                "Layer-5B Hard mode=0 Red-Team Long-4 endurance fork curriculum (exact Phase-A parity): "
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

    _log(
        f"Step 0 ready | C: free={free_gb:.2f} GB | slots={len(slot_paths)} unique_maps={len(unique_paths)} "
        f"ood25_leak={len(leak_audit['offending_slugs'])} | pool_29={len(pool_29_names)} pool_22={len(pool_22_names)} | "
        f"PFSP sums: pooled={sum(w_pooled.values()):.6f} off={sum(w_off.values()):.6f} "
        f"l4={sum(w_l4.values()):.6f} mm={sum(w_mm.values()):.6f}",
        campaign_log,
    )
    return {
        "c_free_gb_start": free_gb,
        "slot_paths": slot_paths,
        "unique_paths": unique_paths,
        "leak_audit": leak_audit,
        "pool_29_dir": str(pool_29_dir),
        "pool_29_names": pool_29_names,
        "pool_22_dir": str(pool_22_dir),
        "pool_22_names": pool_22_names,
        "pfsp_init_path": str(pfsp_init_path),
        "fork_v5_path": str(fork_v5_path),
        "rt_fork_path": str(rt_fork_path),
        "weights_off": w_off,
        "weights_l4": w_l4,
        "weights_mm": w_mm,
        "weights_pooled": w_pooled,
    }


def build_train_search_v5_cmd(
    *,
    slot_paths: Sequence[str],
    init_ckpt: Path,
    pool_22_dir: Path,
    pfsp_init_path: Path,
    fork_v5_path: Path,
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
        "--reset-critic-farm-inc-res-only",
        "--reset-ace-p2-crater-lift", "22.0",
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
        "--seed", str(SEED_V5),
        "--lr", "5.0e-5",
        "--lr-end", "1.5e-5",
        "--critic-lr", "2.5e-4",
        "--critic-warmup-updates", "15",
        "--ent-coef", "0.0012",
        "--ent-coef-end", "0.00030",
        "--sub-ent-mult", "0.06",
        "--actor-adam-eps", "1e-7",
        "--clip-coef", "0.15",
        "--target-kl", "0.02",
        "--gamma", "1.0",
        "--gae-lambda", "0.996",
        "--league-dir", str(pool_22_dir),
        "--league-frac", "0.8462",
        "--pfsp-mode", "nash_adapt",
        "--pfsp-k-sim", "8",
        "--pfsp-switch-every", "1",
        "--pfsp-offside-slots", "3",
        "--pfsp-long4-slots", "2",
        "--pfsp-nash-min-floor", "0.01",
        "--pfsp-nash-single-cap", "0.22",
        "--pfsp-continuous-severity",
        "--pfsp-offside-track",
        "--pfsp-init-weights-json", str(pfsp_init_path),
        "--search-every", "12",
        "--search-roots", "16",
        "--search-pfsp-roots", "8",
        "--search-max-per-map", "2",
        "--search-k", "8",
        "--search-r", "8",
        "--search-h", "144",
        "--search-c-scale", "0.4",
        "--search-ptr-c-scale", "0.6",
        "--search-ptr-kl-weight", "1.0",
        "--search-distill-actor-lr", "1.5e-4",
        "--search-distill-critic-lr", "2.0e-4",
        "--search-distill-steps", "3",
        "--search-probe-ptr",
        "--force-macro-probe",
        "--fork-stages-json", str(fork_v5_path),
        "--fork-match-map",
        "--fork-burnin", "4",
        "--save-dir", str(save_dir),
        "--run-name", "phase2_v5_main_s17_search_v5",
        "--log-file", str(log_file),
    ]


def build_redteam_cmd(
    *,
    name: str,
    map_paths: Sequence[str],
    max_ticks: int,
    init_ckpt: Path,
    target_dir: Path,
    save_dir: Path,
    log_file: Path,
    seed: int,
    dpq_ltc: bool,
    fork_stages_json: Optional[Path] = None,
    data_dir: str = "data",
) -> List[str]:
    cmd = [
        PY_EXE, "-m", "rl.train_v5",
        "--data-dir", data_dir,
        "--map-paths", *list(map_paths),
        "--save-dir", str(save_dir),
        "--run-name", f"v5_redteam_{name}",
        "--init-ckpt", str(init_ckpt),
        "--mode", "0",
        "--league-dir", str(target_dir),
        "--league-frac", "1.0",
        "--pfsp-mode", "uniform",
        "--pfsp-k-sim", "1",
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
        "--updates", "400",
        "--save-every", "100",
        "--exploiter-early-stop-wr", "0.0",
        "--seed", str(int(seed)),
        "--log-file", str(log_file),
    ]
    if dpq_ltc:
        cmd.extend(["--decoupled-ptr-query", "--legal-target-cond"])
    if fork_stages_json is not None:
        cmd.extend([
            "--fork-stages-json", str(fork_stages_json),
            "--fork-match-map",
            "--fork-burnin", "4",
        ])
    return cmd


# =============================================================================
# SHARED BOARD TELEMETRY & ISOLATED GPU WORKERS
# =============================================================================

def _extract_player_board_stats(obs_f32: np.ndarray) -> Dict[str, np.ndarray]:
    from rl.train_v5 import NUM_TOWER_SLOTS, OWN_TOWERS_END, OWN_TOWERS_START, TOWER_FEAT_DIM

    B = obs_f32.shape[0]
    tw = obs_f32[:, OWN_TOWERS_START:OWN_TOWERS_END].reshape(B, NUM_TOWER_SLOTS, TOWER_FEAT_DIM)
    pres = tw[:, :, 0] > 0.5
    is_dart = pres & (tw[:, :, 1] > 0.5)
    is_farm = pres & (tw[:, :, 2] > 0.5)
    is_ace = pres & (tw[:, :, 3] > 0.5)
    p1 = np.rint(tw[:, :, 6] * 4.0).astype(np.int32)
    p2 = np.rint(tw[:, :, 7] * 4.0).astype(np.int32)

    n_farm = is_farm.sum(axis=1).astype(np.int32)
    n_30_plus = (is_farm & (p1 >= 3)).sum(axis=1).astype(np.int32)
    n_40_brf = (is_farm & (p1 >= 4)).sum(axis=1).astype(np.int32)
    n_42_brf = (is_farm & (p1 >= 4) & (p2 >= 2)).sum(axis=1).astype(np.int32)
    n_bank = (is_farm & (p2 >= 3)).sum(axis=1).astype(np.int32)
    n_bia = (is_farm & (p2 >= 4)).sum(axis=1).astype(np.int32)
    n_gz = (is_ace & (p2 >= 4)).sum(axis=1).astype(np.int32)
    n_smfc = (is_dart & (p2 >= 4)).sum(axis=1).astype(np.int32)
    has_ace = is_ace.any(axis=1)
    cash = np.maximum(0.0, np.exp(obs_f32[:, 7].astype(np.float64) * 12.0) - 1.0)

    ai_layers = obs_f32[:, 28:124].reshape(B, 16, 6)[:, :, 2]
    sent_layers = obs_f32[:, 802:898].reshape(B, 16, 6)[:, :, 2]
    has_zomg = (ai_layers.max(axis=1) > 0.96) | (sent_layers.max(axis=1) > 0.96)

    return {
        "n_farm": n_farm,
        "n_30_plus": n_30_plus,
        "n_40_brf": n_40_brf,
        "n_42_brf": n_42_brf,
        "n_bank": n_bank,
        "n_bia": n_bia,
        "n_gz": n_gz,
        "n_smfc": n_smfc,
        "has_ace": has_ace,
        "cash": cash,
        "has_zomg": has_zomg,
        "is_dart": is_dart,
        "is_ace": is_ace,
        "p2": p2,
    }


def _summarize_endurance_arrays(
    *,
    rounds: Sequence[int],
    last_farm_r: Sequence[int],
    peak_30_plus: Sequence[int],
    peak_40_brf: Sequence[int],
    peak_42_brf: Sequence[int],
    peak_bank: Sequence[int],
    peak_bia: Sequence[int],
    gz_built: Sequence[int],
    peak_gz: Sequence[int],
    gz_abilities: Sequence[int],
    smfc_per_game: Sequence[int],
    peak_smfc: Sequence[int],
    smfc_abilities: Sequence[int],
    has_ace: Sequence[bool],
    peak_cash: Sequence[float],
    net_new_42_brf: Optional[Sequence[int]] = None,
    net_new_gz: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    r_arr = np.asarray(rounds, dtype=np.float64)
    lfr = np.asarray(last_farm_r, dtype=np.float64)
    p30 = np.asarray(peak_30_plus, dtype=np.float64)
    p40 = np.asarray(peak_40_brf, dtype=np.float64)
    p42 = np.asarray(peak_42_brf, dtype=np.float64)
    pbnk = np.asarray(peak_bank, dtype=np.float64)
    pbia = np.asarray(peak_bia, dtype=np.float64)
    gzb = np.asarray(gz_built, dtype=np.float64)
    pgz = np.asarray(peak_gz, dtype=np.float64)
    gza = np.asarray(gz_abilities, dtype=np.float64)
    smfc = np.asarray(smfc_per_game, dtype=np.float64)
    psmfc = np.asarray(peak_smfc, dtype=np.float64)
    smfca = np.asarray(smfc_abilities, dtype=np.float64)
    ace = np.asarray(has_ace, dtype=np.float64)
    cash = np.asarray(peak_cash, dtype=np.float64)

    out: Dict[str, Any] = {
        "n_games": int(r_arr.size),
        "n_player_samples": int(p30.size),
        "avg_round": round(float(r_arr.mean()), 2) if r_arr.size else 0.0,
        "median_round": round(float(np.median(r_arr)), 1) if r_arr.size else 0.0,
        "p90_round": round(float(np.percentile(r_arr, 90)), 1) if r_arr.size else 0.0,
        "max_round": int(r_arr.max()) if r_arr.size else 0,
        "pct_r25_plus": round(100.0 * float((r_arr >= 25).mean()), 2) if r_arr.size else 0.0,
        "pct_r30_plus": round(100.0 * float((r_arr >= 30).mean()), 2) if r_arr.size else 0.0,
        "pct_r35_plus": round(100.0 * float((r_arr >= 35).mean()), 2) if r_arr.size else 0.0,
        "pct_r40_plus": round(100.0 * float((r_arr >= 40).mean()), 2) if r_arr.size else 0.0,
        "last_farm_r": round(float(lfr.mean()), 2) if lfr.size else 0.0,
        "last_farm_r_p90": round(float(np.percentile(lfr, 90)), 1) if lfr.size else 0.0,
        "peak_30_plus": round(float(p30.mean()), 3) if p30.size else 0.0,
        "peak_40_brf": round(float(p40.mean()), 3) if p40.size else 0.0,
        "peak_42_brf": round(float(p42.mean()), 3) if p42.size else 0.0,
        "peak_bank": round(float(pbnk.mean()), 3) if pbnk.size else 0.0,
        "peak_bia": round(float(pbia.mean()), 3) if pbia.size else 0.0,
        "pct_games_with_40_brf": round(100.0 * float((p40 >= 1).mean()), 2) if p40.size else 0.0,
        "pct_games_with_42_brf": round(100.0 * float((p42 >= 1).mean()), 2) if p42.size else 0.0,
        "pct_games_with_bia": round(100.0 * float((pbia >= 1).mean()), 2) if pbia.size else 0.0,
        "gz_built_per_game": round(float(gzb.mean()), 4) if gzb.size else 0.0,
        "peak_gz_per_game": round(float(pgz.mean()), 4) if pgz.size else 0.0,
        "gz_abilities_per_game": round(float(gza.mean()), 4) if gza.size else 0.0,
        "smfc_per_game": round(float(smfc.mean()), 3) if smfc.size else 0.0,
        "peak_smfc_towers": round(float(psmfc.mean()), 3) if psmfc.size else 0.0,
        "smfc_abilities_per_game": round(float(smfca.mean()), 3) if smfca.size else 0.0,
        "ace_pct": round(100.0 * float(ace.mean()), 2) if ace.size else 0.0,
        "peak_cash_mean": round(float(cash.mean()), 1) if cash.size else 0.0,
        "peak_cash_median": round(float(np.median(cash)), 1) if cash.size else 0.0,
        "peak_cash_p90": round(float(np.percentile(cash, 90)), 1) if cash.size else 0.0,
        "peak_cash_max": round(float(cash.max()), 1) if cash.size else 0.0,
    }
    if net_new_42_brf is not None:
        arr42 = np.asarray(net_new_42_brf, dtype=np.float64)
        out["net_new_42_brf_per_game"] = round(float(arr42.mean()), 4) if arr42.size else 0.0
    if net_new_gz is not None:
        arrgz = np.asarray(net_new_gz, dtype=np.float64)
        out["net_new_gz_per_game"] = round(float(arrgz.mean()), 4) if arrgz.size else 0.0
    return out


def _eval_fork_h2h_mirrored_impl(
    *,
    model_a: Any,
    model_b: Any,
    snaps_by_slug: Mapping[str, Tuple[str, List[Any]]],
    data_dir: str,
    max_ticks: int,
    device: Any,
    s2r_mask: Any,
    seed: int,
) -> Dict[str, Any]:
    import btdb_env
    import torch
    from rl.cand_map_summary import build_cand_map_summary
    from rl.train_v5 import (
        NUM_TOWER_SLOTS,
        V5_NUM_PTR_TYPES,
        V5_NUM_TYPES,
        V5_OBS_DIM,
        V5_ORACLE_K_DEFAULT,
        _make_bit_masks_24,
        _make_bit_masks_64,
        act_v5_batch,
        apply_sim2real_obs_mask,
    )
    from scripts.eval_v5_scoreboard import two_proportion_z, wilson_ci

    bm64 = _make_bit_masks_64(device)
    bm24 = _make_bit_masks_24(device)

    def _run_half(m_p0: Any, m_p1: Any, half_seed: int) -> Dict[str, Any]:
        p0_wins, draws, p1_wins = 0, 0, 0
        p0_scores: List[float] = []
        end_rounds: List[int] = []
        telem = [
            {"p40": [], "p42": [], "n42": [], "pbnk": [], "pbia": [], "gzb": [], "pgz": [], "smfc": [], "ace": [], "cash": []}
            for _ in range(2)
        ]

        with torch.no_grad():
            for m_i, (slug, (mp, sn_list)) in enumerate(snaps_by_slug.items()):
                B = len(sn_list)
                env = btdb_env.VecOffsideEnv(
                    data_dir, B, 6, max_ticks, 0, 0.0, False, [mp], 0, True, False, half_seed + m_i * 31
                )
                env.set_disable_reserve(True)
                env.set_wait1_only(True)
                cf_np, cxy_np = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
                cf_g = torch.from_numpy(cf_np).to(device=device, dtype=torch.float32)
                cxy_g = torch.from_numpy(cxy_np).to(device=device, dtype=torch.float32)
                ms_g = build_cand_map_summary(cf_g).to(device=device, dtype=torch.float32)
                ok0 = m_p0.encode_oracle_static_keys(cf_g)
                ok1 = m_p1.encode_oracle_static_keys(cf_g)

                obs0 = np.empty((B, V5_OBS_DIM), dtype=np.uint16)
                tm0 = np.empty((B, V5_NUM_TYPES), dtype=np.bool_)
                pm0 = np.empty((B, V5_NUM_PTR_TYPES), dtype=np.uint32)
                pb0 = np.empty((B, 3, 2), dtype=np.uint64)
                obs1 = np.empty((B, V5_OBS_DIM), dtype=np.uint16)
                tm1 = np.empty((B, V5_NUM_TYPES), dtype=np.bool_)
                pm1 = np.empty((B, V5_NUM_PTR_TYPES), dtype=np.uint32)
                pb1 = np.empty((B, 3, 2), dtype=np.uint64)
                mids = np.zeros((B,), dtype=np.int64)
                rew = np.empty((B,), dtype=np.float32)
                done = np.empty((B,), dtype=np.float32)
                rnd = np.empty((B,), dtype=np.int32)
                win = np.empty((B,), dtype=np.int32)
                aw0 = np.ones((B,), dtype=np.uint8)
                dt0 = np.ones((B,), dtype=np.uint8)
                aw1 = np.ones((B,), dtype=np.uint8)
                dt1 = np.ones((B,), dtype=np.uint8)
                z_a2 = np.zeros((B,), dtype=np.int64)

                for i, sn in enumerate(sn_list):
                    env.restore_env(i, sn)
                env.extract_obs_v5_into_bf16(
                    obs0, tm0, pm0, place_mode="oracle_ptr", cand_bits_p0=pb0,
                    obs_p1=obs1, type_mask_p1=tm1, ptr_mask_p1=pm1, cand_bits_p1=pb1, map_ids=mids,
                )
                st0_init = _extract_player_board_stats((obs0.astype(np.uint32) << np.uint32(16)).view(np.float32))
                st1_init = _extract_player_board_stats((obs1.astype(np.uint32) << np.uint32(16)).view(np.float32))

                init_42 = [st0_init["n_42_brf"].copy(), st1_init["n_42_brf"].copy()]
                p40 = [st0_init["n_40_brf"].copy(), st1_init["n_40_brf"].copy()]
                p42 = [st0_init["n_42_brf"].copy(), st1_init["n_42_brf"].copy()]
                pbnk = [st0_init["n_bank"].copy(), st1_init["n_bank"].copy()]
                pbia = [st0_init["n_bia"].copy(), st1_init["n_bia"].copy()]
                pgz = [st0_init["n_gz"].copy(), st1_init["n_gz"].copy()]
                prev_gz = [st0_init["n_gz"].copy(), st1_init["n_gz"].copy()]
                gzb = [np.zeros(B, dtype=np.int32), np.zeros(B, dtype=np.int32)]
                psmfc = [st0_init["n_smfc"].copy(), st1_init["n_smfc"].copy()]
                smfca = [np.zeros(B, dtype=np.int32), np.zeros(B, dtype=np.int32)]
                hace = [st0_init["has_ace"].copy(), st1_init["has_ace"].copy()]
                pcash = [st0_init["cash"].copy(), st1_init["cash"].copy()]

                h0 = m_p0.init_hidden(B, device, dtype=torch.float32)
                h1 = m_p1.init_hidden(B, device, dtype=torch.float32)
                finished = np.zeros((B,), dtype=np.bool_)
                slot_scores = np.full(B, 0.5, dtype=np.float64)
                slot_rnds = np.zeros(B, dtype=np.int32)

                for _ in range(max_ticks // 6 + 32):
                    if finished.all():
                        break
                    o0_f = (obs0.astype(np.uint32) << np.uint32(16)).view(np.float32)
                    o1_f = (obs1.astype(np.uint32) << np.uint32(16)).view(np.float32)
                    st0 = _extract_player_board_stats(o0_f)
                    st1 = _extract_player_board_stats(o1_f)
                    active = ~finished

                    for seat, st in ((0, st0), (1, st1)):
                        p40[seat] = np.where(active, np.maximum(p40[seat], st["n_40_brf"]), p40[seat])
                        p42[seat] = np.where(active, np.maximum(p42[seat], st["n_42_brf"]), p42[seat])
                        pbnk[seat] = np.where(active, np.maximum(pbnk[seat], st["n_bank"]), pbnk[seat])
                        pbia[seat] = np.where(active, np.maximum(pbia[seat], st["n_bia"]), pbia[seat])
                        pgz[seat] = np.where(active, np.maximum(pgz[seat], st["n_gz"]), pgz[seat])
                        gzb[seat] = np.where(active, gzb[seat] + np.maximum(0, st["n_gz"] - prev_gz[seat]), gzb[seat])
                        prev_gz[seat] = np.where(active, st["n_gz"], prev_gz[seat])
                        psmfc[seat] = np.where(active, np.maximum(psmfc[seat], st["n_smfc"]), psmfc[seat])
                        hace[seat] = np.where(active, hace[seat] | st["has_ace"], hace[seat])
                        pcash[seat] = np.where(active, np.maximum(pcash[seat], st["cash"]), pcash[seat])

                    o0_g = apply_sim2real_obs_mask(torch.from_numpy(o0_f).to(device=device, dtype=torch.float32), s2r_mask)
                    o1_g = apply_sim2real_obs_mask(torch.from_numpy(o1_f).to(device=device, dtype=torch.float32), s2r_mask)
                    tm0_g = torch.from_numpy(tm0).to(device=device)
                    tm1_g = torch.from_numpy(tm1).to(device=device)
                    tm0_g[:, 1:3] = False
                    tm0_g[:, 18:24] = False
                    tm1_g[:, 1:3] = False
                    tm1_g[:, 18:24] = False
                    pm0_g = torch.from_numpy(pm0.view(np.int32)).to(device=device)
                    pm1_g = torch.from_numpy(pm1.view(np.int32)).to(device=device)
                    pb0_g = torch.from_numpy(pb0.view(np.int64)).to(device=device)
                    pb1_g = torch.from_numpy(pb1.view(np.int64)).to(device=device)
                    mi_g = torch.from_numpy(mids).to(device=device)

                    out0 = act_v5_batch(
                        model=m_p0, env=env, player_idx=0, env_indices_np=None,
                        obs_actor_gpu=o0_g, obs_priv_gpu=None, tmask_gpu=tm0_g, pmask_gpu=pm0_g,
                        place_bits_gpu=pb0_g, map_ids_gpu=mi_g, awake_mask_gpu=None, awake_mask_cpu=None,
                        h=h0, hc=None, bit_masks_64=bm64, bit_masks_24=bm24, bit_masks_16=None,
                        oracle_static_keys=ok0, oracle_cand_xy=cxy_g, static_map_grid=None,
                        z_gpu=None, greedy=False, compute_logp=False, amp_dtype=torch.float32, map_summaries=ms_g,
                    )
                    out1 = act_v5_batch(
                        model=m_p1, env=env, player_idx=1, env_indices_np=None,
                        obs_actor_gpu=o1_g, obs_priv_gpu=None, tmask_gpu=tm1_g, pmask_gpu=pm1_g,
                        place_bits_gpu=pb1_g, map_ids_gpu=mi_g, awake_mask_gpu=None, awake_mask_cpu=None,
                        h=h1, hc=None, bit_masks_64=bm64, bit_masks_24=bm24, bit_masks_16=None,
                        oracle_static_keys=ok1, oracle_cand_xy=cxy_g, static_map_grid=None,
                        z_gpu=None, greedy=False, compute_logp=False, amp_dtype=torch.float32, map_summaries=ms_g,
                    )
                    h0, h1 = out0["h"], out1["h"]

                    for seat, out_s, st in ((0, out0, st0), (1, out1, st1)):
                        ab_m = active & (out_s["at_np"] == 16)
                        if ab_m.any():
                            for ei in np.flatnonzero(ab_m):
                                sl = int(out_s["arg1_np"][ei])
                                if 0 <= sl < NUM_TOWER_SLOTS and st["is_dart"][ei, sl] and st["p2"][ei, sl] >= 4:
                                    smfca[seat][ei] += 1

                    env.step_v5_into_bf16(
                        out0["at_np"], out0["arg1_np"], z_a2,
                        out1["at_np"], out1["arg1_np"], z_a2,
                        obs0, tm0, pm0, rew, done, rnd, win, aw0, dt0,
                        place_mode="oracle_ptr", cand_bits_p0=pb0,
                        obs_p1=obs1, type_mask_p1=tm1, ptr_mask_p1=pm1, cand_bits_p1=pb1,
                        awake_p1=aw1, dt_p1=dt1, map_ids=mids,
                    )
                    d_b = done > 0.5
                    if d_b.any():
                        jd = d_b & (~finished)
                        for ei in np.flatnonzero(jd):
                            finished[ei] = True
                            slot_rnds[ei] = int(rnd[ei])
                            if win[ei] > 0:
                                p0_wins += 1
                                slot_scores[ei] = 1.0
                            elif win[ei] < 0:
                                p1_wins += 1
                                slot_scores[ei] = 0.0
                            else:
                                draws += 1
                                slot_scores[ei] = 0.5
                        d_g = torch.from_numpy(d_b).to(device=device)
                        h0[:, d_g, :] = 0.0
                        h1[:, d_g, :] = 0.0

                p0_scores.extend(slot_scores.tolist())
                end_rounds.extend(slot_rnds.tolist())
                for seat in (0, 1):
                    telem[seat]["p40"].extend(p40[seat].tolist())
                    telem[seat]["p42"].extend(p42[seat].tolist())
                    telem[seat]["n42"].extend(np.maximum(0, p42[seat] - init_42[seat]).tolist())
                    telem[seat]["pbnk"].extend(pbnk[seat].tolist())
                    telem[seat]["pbia"].extend(pbia[seat].tolist())
                    telem[seat]["gzb"].extend(gzb[seat].tolist())
                    telem[seat]["pgz"].extend(pgz[seat].tolist())
                    telem[seat]["smfc"].extend(np.maximum(psmfc[seat], smfca[seat]).tolist())
                    telem[seat]["ace"].extend(hace[seat].tolist())
                    telem[seat]["cash"].extend(pcash[seat].tolist())

        return {
            "p0_wins": p0_wins, "draws": draws, "p1_wins": p1_wins,
            "completed": p0_wins + draws + p1_wins,
            "p0_scores": p0_scores, "rounds": end_rounds,
            "telem_p0": telem[0], "telem_p1": telem[1],
        }

    ab = _run_half(model_a, model_b, seed)
    ba = _run_half(model_b, model_a, seed)

    a_wins = ab["p0_wins"] + ba["p1_wins"]
    b_wins = ab["p1_wins"] + ba["p0_wins"]
    draws = ab["draws"] + ba["draws"]
    tot = a_wins + draws + b_wins
    wr, lo, hi = wilson_ci(a_wins + 0.5 * draws, tot)

    a_p0_eff = ab["p0_wins"] + 0.5 * ab["draws"]
    a_p1_eff = ba["p1_wins"] + 0.5 * ba["draws"]
    wr_p0, _, _ = wilson_ci(a_p0_eff, ab["completed"])
    wr_p1, _, _ = wilson_ci(a_p1_eff, ba["completed"])
    skew_pp = round(100.0 * (wr_p0 - wr_p1), 2)
    skew_z = round(two_proportion_z(a_p0_eff, ab["completed"], a_p1_eff, ba["completed"]), 3)

    pair_scores = [0.5 * (sa + (1.0 - sb)) for sa, sb in zip(ab["p0_scores"], ba["p0_scores"])]
    plo, phi = _paired_bootstrap_ci(pair_scores, seed=seed ^ 0x5A17)
    all_r = np.asarray(ab["rounds"] + ba["rounds"], dtype=np.float64)

    def _merge_telem(t0: Dict[str, List[Any]], t1: Dict[str, List[Any]]) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for k in ("p40", "p42", "n42", "pbnk", "pbia", "gzb", "pgz", "smfc", "ace", "cash"):
            arr = np.asarray(t0[k] + t1[k], dtype=np.float64)
            if k == "ace":
                out["ace_pct"] = round(100.0 * float(arr.mean()), 2)
            elif k == "cash":
                out["peak_cash_mean"] = round(float(arr.mean()), 1)
            else:
                out[k] = round(float(arr.mean()), 4)
        return out

    return {
        "games": int(tot),
        "wdl": f"{a_wins}-{draws}-{b_wins}",
        "wr_pct": round(100.0 * wr, 2),
        "wilson_ci95_pct": [round(100.0 * lo, 2), round(100.0 * hi, 2)],
        "paired_ci95_pct": [round(100.0 * plo, 2), round(100.0 * phi, 2)],
        "a_as_p0_wr_pct": round(100.0 * wr_p0, 2),
        "a_as_p1_wr_pct": round(100.0 * wr_p1, 2),
        "seat_skew_pp": skew_pp,
        "seat_skew_z": skew_z,
        "avg_round": round(float(all_r.mean()), 2) if all_r.size else 0.0,
        "max_round": int(all_r.max()) if all_r.size else 0,
        "pct_r30_plus": round(100.0 * float((all_r >= 30).mean()), 2) if all_r.size else 0.0,
        "pct_r35_plus": round(100.0 * float((all_r >= 35).mean()), 2) if all_r.size else 0.0,
        "pct_r40_plus": round(100.0 * float((all_r >= 40).mean()), 2) if all_r.size else 0.0,
        "side_a_telem": _merge_telem(ab["telem_p0"], ba["telem_p1"]),
        "side_b_telem": _merge_telem(ab["telem_p1"], ba["telem_p0"]),
    }


def run_h2h_worker(job_json_path: Path) -> int:
    import btdb_env
    import torch
    from rl.train_v5 import V5_OBS_DIM, build_sim2real_obs_mask, load_v5_model
    from scripts.build_fork_archive import load_fork_archive
    from scripts.eval_v5_scoreboard import _load_v5_for_eval, evaluate_v5_h2h_pair

    spec = json.loads(job_json_path.read_text(encoding="utf-8"))
    data_dir = str(spec.get("data_dir", "data"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    s2r_amp = build_sim2real_obs_mask(int(V5_OBS_DIM), device, amp_dtype)
    s2r_f32 = build_sim2real_obs_mask(int(V5_OBS_DIM), device, torch.float32)
    offside_hash = str(btdb_env.sim_hash(data_dir, [OFFSIDE_MAP_REL]))

    cache: Dict[str, Tuple[Any, Dict[str, Any]]] = {}

    def _get(p_str: str) -> Tuple[Any, Dict[str, Any]]:
        k = str(Path(p_str).resolve())
        if k not in cache:
            cache[k] = _load_v5_for_eval(
                Path(p_str), device, amp_dtype, expected_sim_hash=offside_hash, allow_hash_mismatch=True
            )
        return cache[k]

    results: Dict[str, Any] = {}
    for pair in spec.get("pairs", []):
        m_a, meta_a = _get(pair["ckpt_a"])
        m_b, meta_b = _get(pair["ckpt_b"])
        kw = dict(
            model_a=m_a, model_b=m_b, data_dir=data_dir, map_paths=list(pair["map_paths"]),
            n_games=int(pair["n_games"]), batch_size=int(pair.get("batch_size", 100)),
            frame_skip=6, max_ticks=int(pair.get("max_ticks", 28000)),
            greedy=False, sim2real_mask=s2r_amp, device=device, amp_dtype=amp_dtype,
            forbid_farm_a=bool(meta_a.get("forbid_farm", False)),
            forbid_farm_b=bool(meta_b.get("forbid_farm", False)),
            forbid_subbrf_farm_p2_a=bool(meta_a.get("forbid_subbrf_farm_p2", False)),
            forbid_subbrf_farm_p2_b=bool(meta_b.get("forbid_subbrf_farm_p2", False)),
            disable_reserve_a=bool(meta_a.get("disable_reserve", True)),
            disable_reserve_b=bool(meta_b.get("disable_reserve", True)),
            wait1_only_a=bool(meta_a.get("wait1_only", True)),
            wait1_only_b=bool(meta_b.get("wait1_only", True)),
            seed=int(pair.get("seed", 218500)),
        )
        try:
            res = evaluate_v5_h2h_pair(**kw, use_cuda_graph=(device.type == "cuda"))
        except RuntimeError:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            res = evaluate_v5_h2h_pair(**kw, use_cuda_graph=False)
        results[str(pair["label"])] = {
            "games": int(res["completed"]),
            "wdl": f"{res['a_wins']}-{res['draws']}-{res['b_wins']}",
            "wr_pct": round(float(res["wr_pct"]), 2),
            "wilson_ci95_pct": [round(float(res["ci_lo_pct"]), 2), round(float(res["ci_hi_pct"]), 2)],
            "paired_ci95_pct": [round(float(res["paired_ci_lo_pct"]), 2), round(float(res["paired_ci_hi_pct"]), 2)],
            "a_as_p0_wr_pct": float(res.get("a_as_p0_wr_pct", 0.0)),
            "a_as_p1_wr_pct": float(res.get("a_as_p1_wr_pct", 0.0)),
            "seat_skew_pp": float(res.get("seat_skew_pp", 0.0)),
            "seat_skew_z": float(res.get("seat_skew_z", 0.0)),
            "avg_round": float(res.get("avg_round", 0.0)),
            "r18_pct": float(res.get("r18_pct", 0.0)),
            "r20_pct": float(res.get("r20_pct", 0.0)),
            "r25_pct": float(res.get("r25_pct", 0.0)),
            "max_ticks": int(pair.get("max_ticks", 28000)),
        }

    fork_h2h_results: Dict[str, Any] = {}
    for fjob in spec.get("fork_h2h_pairs", []):
        m_a_f32, _ = load_v5_model(fjob["ckpt_a"], device, allow_hash_mismatch=True)
        m_b_f32, _ = load_v5_model(fjob["ckpt_b"], device, allow_hash_mismatch=True)
        m_a_f32 = m_a_f32.to(device=device, dtype=torch.float32).eval()
        m_b_f32 = m_b_f32.to(device=device, dtype=torch.float32).eval()
        snaps_all, _ = load_fork_archive(str(fjob["archive"]))
        rng = np.random.default_rng(int(fjob.get("seed", 218800)))
        snaps_per_map = int(fjob.get("snaps_per_map", 20))
        snaps_by_slug: Dict[str, Tuple[str, List[Any]]] = {}
        for slug, mp in zip(LONG4_SLUGS, LONG4_MAPS):
            pool_s = [s for s in snaps_all if str(getattr(s, "map_slug", "")) == slug]
            pick = rng.choice(len(pool_s), size=min(snaps_per_map, len(pool_s)), replace=False)
            snaps_by_slug[slug] = (mp, [pool_s[int(i)] for i in pick])
        fork_h2h_results[str(fjob["label"])] = _eval_fork_h2h_mirrored_impl(
            model_a=m_a_f32,
            model_b=m_b_f32,
            snaps_by_slug=snaps_by_slug,
            data_dir=data_dir,
            max_ticks=int(fjob.get("max_ticks", 42000)),
            device=device,
            s2r_mask=s2r_f32,
            seed=int(fjob.get("seed", 218800)),
        )

    _write_json_atomic(
        Path(spec["out_json"]),
        {"timestamp_utc": _utc_now(), "results": results, "fork_h2h_results": fork_h2h_results},
    )
    return 0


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


def run_endurance_worker(job_json_path: Path) -> int:
    """
    Dedicated GPU subprocess for Step 4 mechanistic probes:
      1. 192g (64g/map x bloon_circles, vortex, mondrian) Pure-R1 R35-R45 Mirror (max_ticks=42000)
         with last_farm_r, peak_30+, peak_40_brf, peak_42_brf, peak_bank, peak_bia, gz_built, smfc,
         ace_pct, peak_cash + harvests up to 200 live R30-R42 states.
      2. 160g Long-4 Cash-Ready Fork Rollout (40g/map x 4 maps, max_ticks=42000) vs BOTH
         DfaReferenceBot (mode=26) AND GrandmasterDfaBot (mode=21) with BRF/GZ/Bank/BIA telemetry.
      3. Mondrian 500-snap BRF (3-0->4-0, 4-x->4-2) & GZ (0-3->0-4) policy probs, raw
         tower_ptr_logits(verb=P2) ({ace_03, dart, farm_sub, farm_brf}, exact margin), & critic dV_net
         on BOTH Mondrian 500 snaps AND harvested live R30-R42 mirror states.
    """
    import btdb_env
    import torch
    from rl.cand_map_summary import build_cand_map_summary
    from rl.train_v5 import (
        NUM_TOWER_SLOTS,
        OWN_TOWERS_END,
        OWN_TOWERS_START,
        TOWER_FEAT_DIM,
        V5_NUM_PTR_TYPES,
        V5_NUM_TYPES,
        V5_OBS_DIM,
        V5_ORACLE_K_DEFAULT,
        _make_bit_masks_24,
        _make_bit_masks_64,
        act_v5_batch,
        apply_sim2real_obs_mask,
        build_sim2real_obs_mask,
        load_v5_model,
    )
    from scripts.build_fork_archive import load_fork_archive
    from scripts.eval_v5_scoreboard import wilson_ci
    from scripts.probe_stage10_critic_dv import (
        _bootstrap_mean_ci,
        _get_cash_from_obs,
        _recompute_own_farm_econ_tail,
        _set_cash_in_obs,
    )

    spec = json.loads(job_json_path.read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    data_dir = str(spec.get("data_dir", "data"))
    v5_ckpt = str(spec["v5_ckpt"])
    long4_arch = str(spec["long4_archive"])
    out_json = Path(spec["out_json"])
    log_file = Path(spec["log_file"]) if spec.get("log_file") else None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    model, _ = load_v5_model(v5_ckpt, device, allow_hash_mismatch=True)
    model = model.to(device=device, dtype=torch.float32).eval()
    bm64 = _make_bit_masks_64(device)
    bm24 = _make_bit_masks_24(device)
    s2r_mask = build_sim2real_obs_mask(V5_OBS_DIM, device, torch.float32)

    # 1. 192g Pure-R1 R35-R45 Mirror (64g/map x 3 maps, max_ticks=42000)
    t_m0 = time.perf_counter()
    mirror_per_map: Dict[str, Any] = {}
    pooled_m: Dict[str, List[Any]] = {
        "rounds": [], "last_farm_r": [], "peak_30_plus": [], "peak_40_brf": [], "peak_42_brf": [],
        "peak_bank": [], "peak_bia": [], "gz_built": [], "peak_gz": [], "gz_abilities": [],
        "smfc_per_game": [], "peak_smfc": [], "smfc_abilities": [], "has_ace": [], "peak_cash": [],
    }
    harvested_mirror: List[Dict[str, Any]] = []
    cap_per_map = 70

    with torch.no_grad():
        for m_idx, mp in enumerate(MIRROR_MAPS):
            slug = Path(mp).stem
            B = 64
            env = btdb_env.VecOffsideEnv(
                data_dir, B, 6, 42000, 0, 0.0, False, [mp], 0, True, False, 218300 + m_idx * 101
            )
            env.set_disable_reserve(True)
            env.set_wait1_only(True)
            cf_np, cxy_np = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
            cf_g = torch.from_numpy(cf_np).to(device=device, dtype=torch.float32)
            cxy_g = torch.from_numpy(cxy_np).to(device=device, dtype=torch.float32)
            ms_g = build_cand_map_summary(cf_g).to(device=device, dtype=torch.float32)
            ok_g = model.encode_oracle_static_keys(cf_g)

            obs0 = np.empty((B, V5_OBS_DIM), dtype=np.uint16)
            tm0 = np.empty((B, V5_NUM_TYPES), dtype=np.bool_)
            pm0 = np.empty((B, V5_NUM_PTR_TYPES), dtype=np.uint32)
            pb0 = np.empty((B, 3, 2), dtype=np.uint64)
            obs1 = np.empty((B, V5_OBS_DIM), dtype=np.uint16)
            tm1 = np.empty((B, V5_NUM_TYPES), dtype=np.bool_)
            pm1 = np.empty((B, V5_NUM_PTR_TYPES), dtype=np.uint32)
            pb1 = np.empty((B, 3, 2), dtype=np.uint64)
            mids = np.zeros((B,), dtype=np.int64)
            rew = np.empty((B,), dtype=np.float32)
            done = np.empty((B,), dtype=np.float32)
            rnd = np.empty((B,), dtype=np.int32)
            win = np.empty((B,), dtype=np.int32)
            aw0, dt0 = np.ones((B,), np.uint8), np.ones((B,), np.uint8)
            aw1, dt1 = np.ones((B,), np.uint8), np.ones((B,), np.uint8)
            z_a2 = np.zeros((B,), dtype=np.int64)

            env.reset_v5_into_bf16(
                obs0, tm0, pm0, place_mode="oracle_ptr", cand_bits_p0=pb0,
                obs_p1=obs1, type_mask_p1=tm1, ptr_mask_p1=pm1, cand_bits_p1=pb1, map_ids=mids,
            )
            h0 = model.init_hidden(B, device, dtype=torch.float32)
            hc0 = model.init_critic_hidden(B, device, dtype=torch.float32)
            h1 = model.init_hidden(B, device, dtype=torch.float32)
            hc1 = model.init_critic_hidden(B, device, dtype=torch.float32)

            finished = np.zeros((B,), dtype=np.bool_)
            cur_rnd = np.ones((B,), dtype=np.int32)

            lfr = [np.zeros(B, dtype=np.int32), np.zeros(B, dtype=np.int32)]
            p30 = [np.zeros(B, dtype=np.int32), np.zeros(B, dtype=np.int32)]
            p40 = [np.zeros(B, dtype=np.int32), np.zeros(B, dtype=np.int32)]
            p42 = [np.zeros(B, dtype=np.int32), np.zeros(B, dtype=np.int32)]
            pbnk = [np.zeros(B, dtype=np.int32), np.zeros(B, dtype=np.int32)]
            pbia = [np.zeros(B, dtype=np.int32), np.zeros(B, dtype=np.int32)]
            pgz = [np.zeros(B, dtype=np.int32), np.zeros(B, dtype=np.int32)]
            prev_gz = [np.zeros(B, dtype=np.int32), np.zeros(B, dtype=np.int32)]
            gzb = [np.zeros(B, dtype=np.int32), np.zeros(B, dtype=np.int32)]
            gza = [np.zeros(B, dtype=np.int32), np.zeros(B, dtype=np.int32)]
            psmfc = [np.zeros(B, dtype=np.int32), np.zeros(B, dtype=np.int32)]
            smfca = [np.zeros(B, dtype=np.int32), np.zeros(B, dtype=np.int32)]
            hace = [np.zeros(B, dtype=np.bool_), np.zeros(B, dtype=np.bool_)]
            pcash = [np.zeros(B, dtype=np.float64), np.zeros(B, dtype=np.float64)]

            end_rounds_m: List[int] = []
            p0_w, dr_m, p1_w = 0, 0, 0
            map_h_cnt = 0
            last_cap = [np.full(B, -999, dtype=np.int32), np.full(B, -999, dtype=np.int32)]

            for st_i in range(42000 // 6 + 32):
                if finished.all():
                    break
                o0_f = (obs0.astype(np.uint32) << np.uint32(16)).view(np.float32)
                o1_f = (obs1.astype(np.uint32) << np.uint32(16)).view(np.float32)
                st0 = _extract_player_board_stats(o0_f)
                st1 = _extract_player_board_stats(o1_f)
                active = ~finished

                for seat, st in ((0, st0), (1, st1)):
                    has_f = active & (st["n_farm"] > 0)
                    lfr[seat] = np.where(has_f, np.maximum(lfr[seat], cur_rnd), lfr[seat])
                    p30[seat] = np.where(active, np.maximum(p30[seat], st["n_30_plus"]), p30[seat])
                    p40[seat] = np.where(active, np.maximum(p40[seat], st["n_40_brf"]), p40[seat])
                    p42[seat] = np.where(active, np.maximum(p42[seat], st["n_42_brf"]), p42[seat])
                    pbnk[seat] = np.where(active, np.maximum(pbnk[seat], st["n_bank"]), pbnk[seat])
                    pbia[seat] = np.where(active, np.maximum(pbia[seat], st["n_bia"]), pbia[seat])
                    pgz[seat] = np.where(active, np.maximum(pgz[seat], st["n_gz"]), pgz[seat])
                    gzb[seat] = np.where(active, gzb[seat] + np.maximum(0, st["n_gz"] - prev_gz[seat]), gzb[seat])
                    prev_gz[seat] = np.where(active, st["n_gz"], prev_gz[seat])
                    psmfc[seat] = np.where(active, np.maximum(psmfc[seat], st["n_smfc"]), psmfc[seat])
                    hace[seat] = np.where(active, hace[seat] | st["has_ace"], hace[seat])
                    pcash[seat] = np.where(active, np.maximum(pcash[seat], st["cash"]), pcash[seat])

                if map_h_cnt < cap_per_map and len(harvested_mirror) < 200:
                    for seat, o_f, tm_s, pm_s, st, h_s, hc_s in (
                        (0, o0_f, tm0, pm0, st0, h0, hc0),
                        (1, o1_f, tm1, pm1, st1, h1, hc1),
                    ):
                        if map_h_cnt >= cap_per_map or len(harvested_mirror) >= 200:
                            break
                        elig = (
                            active & (cur_rnd >= 30) & (cur_rnd <= 42)
                            & ((st["cash"] >= 14000.0) | st["has_zomg"])
                            & ((st_i - last_cap[seat]) >= 25)
                        )
                        if elig.any():
                            for ei in np.flatnonzero(elig):
                                if map_h_cnt >= cap_per_map or len(harvested_mirror) >= 200:
                                    break
                                tm_c = tm_s[ei].copy()
                                tm_c[1:3] = False
                                tm_c[18:24] = False
                                harvested_mirror.append({
                                    "map_slug": slug,
                                    "seat": seat,
                                    "round": int(cur_rnd[ei]),
                                    "cash": float(st["cash"][ei]),
                                    "has_zomg": bool(st["has_zomg"][ei]),
                                    "obs": o_f[ei].copy(),
                                    "tm": tm_c,
                                    "pm": pm_s[ei].copy(),
                                    "h_act": h_s[:, ei : ei + 1, :].detach().cpu().clone(),
                                    "hc": hc_s[:, ei : ei + 1, :].detach().cpu().clone(),
                                    "map_summary": ms_g[0:1].detach().cpu().clone(),
                                })
                                last_cap[seat][ei] = st_i
                                map_h_cnt += 1

                o0_g = torch.from_numpy(o0_f).to(device=device, dtype=torch.float32)
                o1_g = torch.from_numpy(o1_f).to(device=device, dtype=torch.float32)
                o0_act = apply_sim2real_obs_mask(o0_g, s2r_mask)
                o1_act = apply_sim2real_obs_mask(o1_g, s2r_mask)
                tm0_g = torch.from_numpy(tm0).to(device=device)
                tm1_g = torch.from_numpy(tm1).to(device=device)
                tm0_g[:, 1:3] = False
                tm0_g[:, 18:24] = False
                tm1_g[:, 1:3] = False
                tm1_g[:, 18:24] = False
                pm0_g = torch.from_numpy(pm0.view(np.int32)).to(device=device)
                pm1_g = torch.from_numpy(pm1.view(np.int32)).to(device=device)
                pb0_g = torch.from_numpy(pb0.view(np.int64)).to(device=device)
                pb1_g = torch.from_numpy(pb1.view(np.int64)).to(device=device)
                mi_g = torch.from_numpy(mids).to(device=device)
                ms_step = ms_g.index_select(0, mi_g) if model.map_summary_dim > 0 else None

                out0 = act_v5_batch(
                    model=model, env=env, player_idx=0, env_indices_np=None,
                    obs_actor_gpu=o0_act, obs_priv_gpu=None, tmask_gpu=tm0_g, pmask_gpu=pm0_g,
                    place_bits_gpu=pb0_g, map_ids_gpu=mi_g, awake_mask_gpu=None, awake_mask_cpu=None,
                    h=h0, hc=None, bit_masks_64=bm64, bit_masks_24=bm24, bit_masks_16=None,
                    oracle_static_keys=ok_g, oracle_cand_xy=cxy_g, static_map_grid=None,
                    z_gpu=None, greedy=False, compute_logp=False, amp_dtype=torch.float32, map_summaries=ms_g,
                )
                out1 = act_v5_batch(
                    model=model, env=env, player_idx=1, env_indices_np=None,
                    obs_actor_gpu=o1_act, obs_priv_gpu=None, tmask_gpu=tm1_g, pmask_gpu=pm1_g,
                    place_bits_gpu=pb1_g, map_ids_gpu=mi_g, awake_mask_gpu=None, awake_mask_cpu=None,
                    h=h1, hc=None, bit_masks_64=bm64, bit_masks_24=bm24, bit_masks_16=None,
                    oracle_static_keys=ok_g, oracle_cand_xy=cxy_g, static_map_grid=None,
                    z_gpu=None, greedy=False, compute_logp=False, amp_dtype=torch.float32, map_summaries=ms_g,
                )
                h0, h1 = out0["h"], out1["h"]
                _, hc0 = model.forward_critic_step(o0_g, hc0, z=None, map_summary=ms_step)
                _, hc1 = model.forward_critic_step(o1_g, hc1, z=None, map_summary=ms_step)

                for seat, out_s, st in ((0, out0, st0), (1, out1, st1)):
                    ab_mask = active & (out_s["at_np"] == 16)
                    if ab_mask.any():
                        for ei in np.flatnonzero(ab_mask):
                            sl = int(out_s["arg1_np"][ei])
                            if 0 <= sl < NUM_TOWER_SLOTS:
                                if st["is_ace"][ei, sl] and st["p2"][ei, sl] >= 4:
                                    gza[seat][ei] += 1
                                elif st["is_dart"][ei, sl] and st["p2"][ei, sl] >= 4:
                                    smfca[seat][ei] += 1

                env.step_v5_into_bf16(
                    out0["at_np"], out0["arg1_np"], z_a2,
                    out1["at_np"], out1["arg1_np"], z_a2,
                    obs0, tm0, pm0, rew, done, rnd, win, aw0, dt0,
                    place_mode="oracle_ptr", cand_bits_p0=pb0,
                    obs_p1=obs1, type_mask_p1=tm1, ptr_mask_p1=pm1, cand_bits_p1=pb1,
                    awake_p1=aw1, dt_p1=dt1, map_ids=mids,
                )
                cur_rnd = rnd.copy()
                d_b = done > 0.5
                if d_b.any():
                    jd = d_b & (~finished)
                    for ei in np.flatnonzero(jd):
                        finished[ei] = True
                        end_rounds_m.append(int(rnd[ei]))
                        if win[ei] > 0:
                            p0_w += 1
                        elif win[ei] < 0:
                            p1_w += 1
                        else:
                            dr_m += 1
                    d_g = torch.from_numpy(d_b).to(device=device)
                    h0[:, d_g, :] = 0.0
                    hc0[:, d_g, :] = 0.0
                    h1[:, d_g, :] = 0.0
                    hc1[:, d_g, :] = 0.0
                    cur_rnd[d_b] = 1

            m_lfr = np.concatenate([lfr[0], lfr[1]]).tolist()
            m_p30 = np.concatenate([p30[0], p30[1]]).tolist()
            m_p40 = np.concatenate([p40[0], p40[1]]).tolist()
            m_p42 = np.concatenate([p42[0], p42[1]]).tolist()
            m_pbnk = np.concatenate([pbnk[0], pbnk[1]]).tolist()
            m_pbia = np.concatenate([pbia[0], pbia[1]]).tolist()
            m_gzb = np.concatenate([gzb[0], gzb[1]]).tolist()
            m_pgz = np.concatenate([pgz[0], pgz[1]]).tolist()
            m_gza = np.concatenate([gza[0], gza[1]]).tolist()
            m_psmfc = np.concatenate([psmfc[0], psmfc[1]]).tolist()
            m_smfca = np.concatenate([smfca[0], smfca[1]]).tolist()
            m_smfc = np.maximum(np.concatenate([psmfc[0], psmfc[1]]), np.concatenate([smfca[0], smfca[1]])).tolist()
            m_ace = np.concatenate([hace[0], hace[1]]).tolist()
            m_cash = np.concatenate([pcash[0], pcash[1]]).tolist()

            m_sum = _summarize_endurance_arrays(
                rounds=end_rounds_m, last_farm_r=m_lfr, peak_30_plus=m_p30, peak_40_brf=m_p40,
                peak_42_brf=m_p42, peak_bank=m_pbnk, peak_bia=m_pbia,
                gz_built=m_gzb, peak_gz=m_pgz, gz_abilities=m_gza,
                smfc_per_game=m_smfc, peak_smfc=m_psmfc, smfc_abilities=m_smfca,
                has_ace=m_ace, peak_cash=m_cash,
            )
            m_sum["mirror_p0_wdl"] = f"{p0_w}-{dr_m}-{p1_w}"
            m_sum["harvested_r30_42_states"] = int(map_h_cnt)
            mirror_per_map[slug] = m_sum

            for k_arr, vals in (
                ("rounds", end_rounds_m), ("last_farm_r", m_lfr), ("peak_30_plus", m_p30),
                ("peak_40_brf", m_p40), ("peak_42_brf", m_p42), ("peak_bank", m_pbnk),
                ("peak_bia", m_pbia), ("gz_built", m_gzb), ("peak_gz", m_pgz),
                ("gz_abilities", m_gza), ("smfc_per_game", m_smfc), ("peak_smfc", m_psmfc),
                ("smfc_abilities", m_smfca), ("has_ace", m_ace), ("peak_cash", m_cash),
            ):
                pooled_m[k_arr].extend(vals)
            _log(
                f"[Mirror192][{slug}] avgR={m_sum['avg_round']} maxR={m_sum['max_round']} "
                f"R30/35/40={m_sum['pct_r30_plus']:.1f}/{m_sum['pct_r35_plus']:.1f}/{m_sum['pct_r40_plus']:.1f}% | "
                f"lastFarmR={m_sum['last_farm_r']} 30+={m_sum['peak_30_plus']:.2f} 40={m_sum['peak_40_brf']:.2f} "
                f"42={m_sum['peak_42_brf']:.2f} bnk={m_sum['peak_bank']:.2f} bia={m_sum['peak_bia']:.2f} "
                f"GZ={m_sum['gz_built_per_game']:.3f} SMFC={m_sum['smfc_per_game']:.2f} Ace={m_sum['ace_pct']:.1f}% "
                f"cash=${m_sum['peak_cash_mean']:.0f}",
                log_file,
            )

    mirror_pooled = _summarize_endurance_arrays(**pooled_m)
    mirror_pooled["harvested_r30_42_states_total"] = len(harvested_mirror)
    mirror_res = {
        "max_ticks": 42000,
        "games_per_map": 64,
        "total_games": 192,
        "elapsed_s": round(time.perf_counter() - t_m0, 2),
        "per_map": mirror_per_map,
        "pooled": mirror_pooled,
    }

    # 2. 160g Long-4 Cash-Ready Forks (40g/map x 4 maps, max_ticks=42000) vs DfaRef (26) + Grandmaster (21)
    t_f0 = time.perf_counter()
    snaps_all, _ = load_fork_archive(long4_arch)
    rng_f = np.random.default_rng(218401)
    snaps_40_by_map: Dict[str, Tuple[str, List[Any]]] = {}
    for slug, mp in zip(LONG4_SLUGS, LONG4_MAPS):
        pool_s = [s for s in snaps_all if str(getattr(s, "map_slug", "")) == slug]
        pick = rng_f.choice(len(pool_s), size=min(40, len(pool_s)), replace=False)
        snaps_40_by_map[slug] = (mp, [pool_s[int(i)] for i in pick])

    forks_160_res: Dict[str, Any] = {}
    with torch.no_grad():
        for b_idx, (bot_name, bot_mode) in enumerate((("DfaReferenceBot", 26), ("GrandmasterDfaBot", 21))):
            wins, draws, losses = 0, 0, 0
            per_map_f: Dict[str, Any] = {}
            all_r, all_lfr, all_p30, all_p40, all_p42, all_n42 = [], [], [], [], [], []
            all_pbnk, all_pbia, all_gzb, all_pgz, all_ngz, all_gza = [], [], [], [], [], []
            all_smfc, all_psmfc, all_smfca, all_ace, all_cash = [], [], [], [], []

            for m_i, (slug, (mp, sn_list)) in enumerate(snaps_40_by_map.items()):
                B = len(sn_list)
                env = btdb_env.VecOffsideEnv(
                    data_dir, B, 6, 42000, bot_mode, 0.0, False, [mp], 0, True, False, 218420 + b_idx * 50 + m_i * 11
                )
                env.set_disable_reserve(True)
                env.set_wait1_only(True)
                cf_np, cxy_np = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
                cf_g = torch.from_numpy(cf_np).to(device=device, dtype=torch.float32)
                cxy_g = torch.from_numpy(cxy_np).to(device=device, dtype=torch.float32)
                ms_g = build_cand_map_summary(cf_g).to(device=device, dtype=torch.float32)
                ok_g = model.encode_oracle_static_keys(cf_g)

                obs_u16 = np.empty((B, V5_OBS_DIM), dtype=np.uint16)
                tm_np = np.empty((B, V5_NUM_TYPES), dtype=np.bool_)
                pm_np = np.empty((B, V5_NUM_PTR_TYPES), dtype=np.uint32)
                pb_np = np.empty((B, 3, 2), dtype=np.uint64)
                mids = np.zeros((B,), dtype=np.int64)
                rew = np.empty((B,), dtype=np.float32)
                done = np.empty((B,), dtype=np.float32)
                rnd = np.empty((B,), dtype=np.int32)
                win = np.empty((B,), dtype=np.int32)
                aw, dt = np.ones((B,), np.uint8), np.ones((B,), np.uint8)
                z_a2 = np.zeros((B,), dtype=np.int64)

                for i, sn in enumerate(sn_list):
                    env.restore_env(i, sn)
                env.extract_obs_v5_into_bf16(
                    obs_u16, tm_np, pm_np, place_mode="oracle_ptr", cand_bits_p0=pb_np, map_ids=mids
                )
                obs0_f = (obs_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
                st_init = _extract_player_board_stats(obs0_f)
                cur_rnd = np.rint(obs0_f[:, 0] * 40.0).astype(np.int32)

                lfr_m = np.where(st_init["n_farm"] > 0, cur_rnd, 0).astype(np.int32)
                p30_m = st_init["n_30_plus"].copy()
                p40_m = st_init["n_40_brf"].copy()
                p42_m = st_init["n_42_brf"].copy()
                init_42 = st_init["n_42_brf"].copy()
                pbnk_m = st_init["n_bank"].copy()
                pbia_m = st_init["n_bia"].copy()
                pgz_m = st_init["n_gz"].copy()
                init_gz = st_init["n_gz"].copy()
                prev_gz_m = st_init["n_gz"].copy()
                gzb_m = np.zeros(B, dtype=np.int32)
                gza_m = np.zeros(B, dtype=np.int32)
                psmfc_m = st_init["n_smfc"].copy()
                smfca_m = np.zeros(B, dtype=np.int32)
                hace_m = st_init["has_ace"].copy()
                pcash_m = st_init["cash"].copy()

                h_l = model.init_hidden(B, device, dtype=torch.float32)
                finished = np.zeros((B,), dtype=np.bool_)
                w_m, d_m, l_m = 0, 0, 0
                r_m: List[int] = []

                for _ in range(42000 // 6 + 32):
                    if finished.all():
                        break
                    obs_f = (obs_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
                    st = _extract_player_board_stats(obs_f)
                    active = ~finished
                    lfr_m = np.where(active & (st["n_farm"] > 0), np.maximum(lfr_m, cur_rnd), lfr_m)
                    p30_m = np.where(active, np.maximum(p30_m, st["n_30_plus"]), p30_m)
                    p40_m = np.where(active, np.maximum(p40_m, st["n_40_brf"]), p40_m)
                    p42_m = np.where(active, np.maximum(p42_m, st["n_42_brf"]), p42_m)
                    pbnk_m = np.where(active, np.maximum(pbnk_m, st["n_bank"]), pbnk_m)
                    pbia_m = np.where(active, np.maximum(pbia_m, st["n_bia"]), pbia_m)
                    pgz_m = np.where(active, np.maximum(pgz_m, st["n_gz"]), pgz_m)
                    gzb_m = np.where(active, gzb_m + np.maximum(0, st["n_gz"] - prev_gz_m), gzb_m)
                    prev_gz_m = np.where(active, st["n_gz"], prev_gz_m)
                    psmfc_m = np.where(active, np.maximum(psmfc_m, st["n_smfc"]), psmfc_m)
                    hace_m = np.where(active, hace_m | st["has_ace"], hace_m)
                    pcash_m = np.where(active, np.maximum(pcash_m, st["cash"]), pcash_m)

                    obs_g = torch.from_numpy(obs_f).to(device=device, dtype=torch.float32)
                    obs_act = apply_sim2real_obs_mask(obs_g, s2r_mask)
                    tm_g = torch.from_numpy(tm_np).to(device=device)
                    tm_g[:, 1:3] = False
                    tm_g[:, 18:24] = False
                    pm_g = torch.from_numpy(pm_np.view(np.int32)).to(device=device)
                    pb_g = torch.from_numpy(pb_np.view(np.int64)).to(device=device)
                    mi_g = torch.from_numpy(mids).to(device=device)
                    out_a = act_v5_batch(
                        model=model, env=env, player_idx=0, env_indices_np=None,
                        obs_actor_gpu=obs_act, obs_priv_gpu=None, tmask_gpu=tm_g, pmask_gpu=pm_g,
                        place_bits_gpu=pb_g, map_ids_gpu=mi_g, awake_mask_gpu=None, awake_mask_cpu=None,
                        h=h_l, hc=None, bit_masks_64=bm64, bit_masks_24=bm24, bit_masks_16=None,
                        oracle_static_keys=ok_g, oracle_cand_xy=cxy_g, static_map_grid=None,
                        z_gpu=None, greedy=False, compute_logp=False, amp_dtype=torch.float32, map_summaries=ms_g,
                    )
                    h_l = out_a["h"]

                    ab_mask = active & (out_a["at_np"] == 16)
                    if ab_mask.any():
                        for ei in np.flatnonzero(ab_mask):
                            sl = int(out_a["arg1_np"][ei])
                            if 0 <= sl < NUM_TOWER_SLOTS:
                                if st["is_ace"][ei, sl] and st["p2"][ei, sl] >= 4:
                                    gza_m[ei] += 1
                                elif st["is_dart"][ei, sl] and st["p2"][ei, sl] >= 4:
                                    smfca_m[ei] += 1

                    env.step_v5_into_bf16(
                        out_a["at_np"], out_a["arg1_np"], z_a2, None, None, None,
                        obs_u16, tm_np, pm_np, rew, done, rnd, win, aw, dt,
                        place_mode="oracle_ptr", cand_bits_p0=pb_np, map_ids=mids,
                    )
                    cur_rnd = rnd.copy()
                    d_b = done > 0.5
                    if d_b.any():
                        jd = d_b & (~finished)
                        for ei in np.flatnonzero(jd):
                            finished[ei] = True
                            r_m.append(int(rnd[ei]))
                            if win[ei] > 0:
                                w_m += 1
                            elif win[ei] < 0:
                                l_m += 1
                            else:
                                d_m += 1
                        d_g = torch.from_numpy(d_b).to(device=device)
                        h_l[:, d_g, :] = 0.0

                n42_m = np.maximum(0, p42_m - init_42)
                ngz_m = np.maximum(0, pgz_m - init_gz)
                smfc_m = np.maximum(psmfc_m, smfca_m)
                wr_m, lo_m, hi_m = wilson_ci(w_m + 0.5 * d_m, w_m + d_m + l_m)
                msum = _summarize_endurance_arrays(
                    rounds=r_m, last_farm_r=lfr_m.tolist(), peak_30_plus=p30_m.tolist(),
                    peak_40_brf=p40_m.tolist(), peak_42_brf=p42_m.tolist(), peak_bank=pbnk_m.tolist(),
                    peak_bia=pbia_m.tolist(), gz_built=gzb_m.tolist(), peak_gz=pgz_m.tolist(),
                    gz_abilities=gza_m.tolist(), smfc_per_game=smfc_m.tolist(), peak_smfc=psmfc_m.tolist(),
                    smfc_abilities=smfca_m.tolist(), has_ace=hace_m.tolist(), peak_cash=pcash_m.tolist(),
                    net_new_42_brf=n42_m.tolist(), net_new_gz=ngz_m.tolist(),
                )
                msum.update({
                    "wdl": f"{w_m}-{d_m}-{l_m}",
                    "wr_pct": round(100.0 * wr_m, 2),
                    "wilson_ci95_pct": [round(100.0 * lo_m, 2), round(100.0 * hi_m, 2)],
                })
                per_map_f[slug] = msum

                wins += w_m
                draws += d_m
                losses += l_m
                all_r.extend(r_m)
                all_lfr.extend(lfr_m.tolist())
                all_p30.extend(p30_m.tolist())
                all_p40.extend(p40_m.tolist())
                all_p42.extend(p42_m.tolist())
                all_n42.extend(n42_m.tolist())
                all_pbnk.extend(pbnk_m.tolist())
                all_pbia.extend(pbia_m.tolist())
                all_gzb.extend(gzb_m.tolist())
                all_pgz.extend(pgz_m.tolist())
                all_ngz.extend(ngz_m.tolist())
                all_gza.extend(gza_m.tolist())
                all_smfc.extend(smfc_m.tolist())
                all_psmfc.extend(psmfc_m.tolist())
                all_smfca.extend(smfca_m.tolist())
                all_ace.extend(hace_m.tolist())
                all_cash.extend(pcash_m.tolist())

            tot = wins + draws + losses
            wr, lo, hi = wilson_ci(wins + 0.5 * draws, tot)
            bsum = _summarize_endurance_arrays(
                rounds=all_r, last_farm_r=all_lfr, peak_30_plus=all_p30, peak_40_brf=all_p40,
                peak_42_brf=all_p42, peak_bank=all_pbnk, peak_bia=all_pbia,
                gz_built=all_gzb, peak_gz=all_pgz, gz_abilities=all_gza,
                smfc_per_game=all_smfc, peak_smfc=all_psmfc, smfc_abilities=all_smfca,
                has_ace=all_ace, peak_cash=all_cash, net_new_42_brf=all_n42, net_new_gz=all_ngz,
            )
            bsum.update({
                "bot_mode": bot_mode,
                "wdl": f"{wins}-{draws}-{losses}",
                "wr_pct": round(100.0 * wr, 2),
                "wilson_ci95_pct": [round(100.0 * lo, 2), round(100.0 * hi, 2)],
                "per_map": per_map_f,
            })
            forks_160_res[bot_name] = bsum
            _log(
                f"[Long4Forks160][vs {bot_name} m={bot_mode}] WR={bsum['wr_pct']:.2f}% ({bsum['wdl']}, "
                f"CI {bsum['wilson_ci95_pct']}) avgR={bsum['avg_round']} peak42={bsum['peak_42_brf']:.2f} "
                f"(net+{bsum['net_new_42_brf_per_game']:.3f}) gz_built={bsum['gz_built_per_game']:.3f} "
                f"(net+{bsum['net_new_gz_per_game']:.3f}) bia={bsum['peak_bia']:.2f} smfc={bsum['smfc_per_game']:.2f}",
                log_file,
            )
    forks_160_res["_meta"] = {"max_ticks": 42000, "games_per_bot": 160, "elapsed_s": round(time.perf_counter() - t_f0, 2)}

    # 3. Mondrian 500-snap + harvested mirror states: policy probs, raw tower_ptr_logits(verb=P2), critic dV_net
    t_c0 = time.perf_counter()

    def _stats_1d(vals: np.ndarray) -> Dict[str, Any]:
        arr = np.asarray(vals, dtype=np.float64).reshape(-1)
        if arr.size == 0:
            return {"n_slots": 0, "mean": None, "median": None, "std": None, "min": None, "max": None}
        return {
            "n_slots": int(arr.size),
            "mean": round(float(arr.mean()), 4),
            "median": round(float(np.median(arr)), 4),
            "std": round(float(arr.std()), 4),
            "min": round(float(arr.min()), 4),
            "max": round(float(arr.max()), 4),
        }

    @torch.no_grad()
    def _analyze_batch(
        label: str,
        obs_np: np.ndarray,
        tm_np_in: np.ndarray,
        pm_np_in: np.ndarray,
        ms_t: torch.Tensor,
        h_in: Optional[torch.Tensor],
        hc_in: Optional[torch.Tensor],
    ) -> Dict[str, Any]:
        N = int(obs_np.shape[0])
        if N == 0:
            return {"label": label, "n_states": 0}
        tm_use = tm_np_in.copy()
        tm_use[:, 1:3] = False
        tm_use[:, 18:24] = False

        obs_g = torch.from_numpy(obs_np).to(device=device, dtype=torch.float32)
        obs_act = apply_sim2real_obs_mask(obs_g, s2r_mask)
        tm_g = torch.from_numpy(tm_use).to(device=device)
        pm_g = torch.from_numpy(pm_np_in.view(np.int32)).to(device=device)
        pm_p12_bool = (pm_g[:, :2].unsqueeze(-1) & bm24.view(1, 1, 24)) != 0
        ms_u = ms_t.to(device=device, dtype=torch.float32) if model.map_summary_dim > 0 else None
        h0 = h_in.to(device=device, dtype=torch.float32) if h_in is not None else model.init_hidden(N, device, dtype=torch.float32)
        hc0 = hc_in.to(device=device, dtype=torch.float32) if hc_in is not None else model.init_critic_hidden(N, device, dtype=torch.float32)

        if bool(getattr(model, "legal_target_cond", False)):
            tl, ho, _ = model.forward_actor_step(obs_act, h0, z=None, map_summary=ms_u, ptr_mask=pm_p12_bool)
        else:
            tl, ho, _ = model.forward_actor_step(obs_act, h0, z=None, map_summary=ms_u)
        tl_m = tl.masked_fill(~tm_g, -1e9)
        p_type = torch.softmax(tl_m, dim=-1).cpu().numpy()

        rv_base, _ = model.forward_critic_step(obs_g, hc0, z=None, map_summary=ms_u)
        v_base = model.value_from_raw(rv_base).cpu().numpy()

        v_p1 = torch.zeros((N,), device=device, dtype=torch.long)
        v_p2 = torch.ones((N,), device=device, dtype=torch.long)
        pl_p1 = model.tower_ptr_logits(ho, obs_act, v_p1).cpu().numpy()
        pl_p2 = model.tower_ptr_logits(ho, obs_act, v_p2).cpu().numpy()

        tw = obs_np[:, OWN_TOWERS_START:OWN_TOWERS_END].reshape(N, NUM_TOWER_SLOTS, TOWER_FEAT_DIM)
        pres = tw[:, :, 0] > 0.5
        is_dart = pres & (tw[:, :, 1] > 0.5)
        is_farm = pres & (tw[:, :, 2] > 0.5)
        is_ace = pres & (tw[:, :, 3] > 0.5)
        p1 = np.rint(tw[:, :, 6] * 4.0).astype(np.int32)
        p2 = np.rint(tw[:, :, 7] * 4.0).astype(np.int32)

        bits24 = (np.uint32(1) << np.arange(24, dtype=np.uint32))[None, :]
        pm_p1_b = (pm_np_in[:, 0:1] & bits24) != 0
        pm_p2_b = (pm_np_in[:, 1:2] & bits24) != 0

        brf30_slot = is_farm & (p1 == 3) & pm_p1_b & tm_use[:, 6:7]
        brf4x_slot = is_farm & (p1 == 4) & (p2 < 2) & pm_p2_b & tm_use[:, 7:8]
        gz03_slot = is_ace & (p2 == 3) & pm_p2_b & tm_use[:, 7:8]

        idx_brf30 = np.flatnonzero(brf30_slot.any(axis=1))
        idx_brf4x = np.flatnonzero(brf4x_slot.any(axis=1))
        idx_gz03 = np.flatnonzero(gz03_slot.any(axis=1))

        def _probe_prob(idxs: np.ndarray, act_idx: int, pl_mat: np.ndarray, tgt_mask: np.ndarray, legal_mask: np.ndarray) -> Dict[str, Any]:
            if idxs.size == 0:
                return {"n_legal": 0, "p_type_pct": None, "p_ptr_given_type_pct": None, "joint_p_pct": None, "p_wait1_pct": None}
            lm = legal_mask[idxs]
            pl_sub = np.where(lm, pl_mat[idxs], -1e9)
            pl_shift = pl_sub - pl_sub.max(axis=1, keepdims=True)
            ex = np.exp(pl_shift) * lm.astype(np.float64)
            p_ptr = ex / np.maximum(ex.sum(axis=1, keepdims=True), 1e-12)
            p_tgt = (p_ptr * tgt_mask[idxs].astype(np.float64)).sum(axis=1)
            pt = p_type[idxs, act_idx]
            pw = p_type[idxs, 0]
            return {
                "n_legal": int(idxs.size),
                "p_type_pct": round(100.0 * float(pt.mean()), 4),
                "p_ptr_given_type_pct": round(100.0 * float(p_tgt.mean()), 4),
                "joint_p_pct": round(100.0 * float((pt * p_tgt).mean()), 4),
                "p_wait1_pct": round(100.0 * float(pw.mean()), 4),
            }

        cls_present = {
            "ace_03": is_ace & (p2 == 3),
            "dart": is_dart,
            "farm_sub": is_farm & (p1 < 4),
            "farm_brf": is_farm & (p1 >= 4),
        }
        cls_legal = {k: (m & pm_p2_b) for k, m in cls_present.items()}

        gz_h2h: Dict[str, Any] = {"n_states": int(idx_gz03.size)}
        if idx_gz03.size > 0:
            gz_h2h["legal_p2_logits"] = {
                k: _stats_1d(pl_p2[idx_gz03][cls_legal[k][idx_gz03]])
                for k in ("ace_03", "dart", "farm_sub", "farm_brf")
            }
            gz_h2h["present_logits"] = {
                k: _stats_1d(pl_p2[idx_gz03][cls_present[k][idx_gz03]])
                for k in ("ace_03", "dart", "farm_sub", "farm_brf")
            }
            margins: List[float] = []
            argmax_ace = 0
            top_comp: Dict[str, int] = {"dart": 0, "farm_sub": 0, "farm_brf": 0, "other_ace": 0, "only_ace": 0}
            for si in idx_gz03:
                ace_slots = np.flatnonzero(gz03_slot[si])
                other_slots = np.flatnonzero(pm_p2_b[si] & (~gz03_slot[si]))
                best_ace = float(pl_p2[si, ace_slots].max())
                if other_slots.size == 0:
                    argmax_ace += 1
                    top_comp["only_ace"] += 1
                    continue
                bo_idx = int(other_slots[int(np.argmax(pl_p2[si, other_slots]))])
                bo_val = float(pl_p2[si, bo_idx])
                margins.append(best_ace - bo_val)
                if best_ace > bo_val:
                    argmax_ace += 1
                if is_dart[si, bo_idx]:
                    top_comp["dart"] += 1
                elif is_farm[si, bo_idx] and p1[si, bo_idx] >= 4:
                    top_comp["farm_brf"] += 1
                elif is_farm[si, bo_idx]:
                    top_comp["farm_sub"] += 1
                else:
                    top_comp["other_ace"] += 1
            gz_h2h["ace_minus_best_other_legal"] = _stats_1d(np.asarray(margins, dtype=np.float64))
            gz_h2h["pct_ace03_is_argmax"] = round(100.0 * argmax_ace / float(idx_gz03.size), 2)
            gz_h2h["top_competitor_class_counts"] = top_comp

        critic_dv: Dict[str, Any] = {}
        for cname, idxs, smask, kind, post_p1, post_p2, cost in (
            ("brf_30_to_40", idx_brf30[:150], brf30_slot, "farm", 4, None, 12500.0),
            ("gz_03_to_04", idx_gz03[:150], gz03_slot, "ace", None, 4, 14000.0),
        ):
            n_c = int(idxs.size)
            if n_c == 0:
                critic_dv[cname] = {"n": 0, "dV_net": None, "dV_gross": None}
                continue
            o_pre = obs_np[idxs].copy()
            o_net = obs_np[idxs].copy()
            o_grs = obs_np[idxs].copy()
            for j, si in enumerate(idxs):
                sl = int(np.flatnonzero(smask[si])[0])
                off = OWN_TOWERS_START + sl * TOWER_FEAT_DIM
                for arr in (o_net, o_grs):
                    if post_p1 is not None:
                        arr[j, off + 6] = post_p1 * 0.25
                    if post_p2 is not None:
                        arr[j, off + 7] = post_p2 * 0.25
                c_pre = max(_get_cash_from_obs(o_pre[j]), cost + 250.0)
                _set_cash_in_obs(o_pre[j], c_pre)
                _set_cash_in_obs(o_net[j], max(0.0, c_pre - cost))
                _set_cash_in_obs(o_grs[j], c_pre)
                if kind == "farm":
                    _recompute_own_farm_econ_tail(o_pre[j])
                    _recompute_own_farm_econ_tail(o_net[j])
                    _recompute_own_farm_econ_tail(o_grs[j])
            pre_g = torch.from_numpy(o_pre).to(device=device, dtype=torch.float32)
            net_g = torch.from_numpy(o_net).to(device=device, dtype=torch.float32)
            grs_g = torch.from_numpy(o_grs).to(device=device, dtype=torch.float32)
            hc_sub = hc0[:, idxs, :].contiguous()
            ms_sub = ms_u[idxs] if ms_u is not None else None
            vp = model.value_from_raw(model.forward_critic_step(pre_g, hc_sub, z=None, map_summary=ms_sub)[0]).cpu().numpy()
            vn = model.value_from_raw(model.forward_critic_step(net_g, hc_sub, z=None, map_summary=ms_sub)[0]).cpu().numpy()
            vg = model.value_from_raw(model.forward_critic_step(grs_g, hc_sub, z=None, map_summary=ms_sub)[0]).cpu().numpy()
            critic_dv[cname] = {
                "n": n_c,
                "dV_net": _bootstrap_mean_ci(vn - vp, n_boot=3000, seed=218451),
                "dV_gross": _bootstrap_mean_ci(vg - vp, n_boot=3000, seed=218452),
            }

        return {
            "label": label,
            "n_states": N,
            "critic_v_mean": round(float(v_base.mean()), 5),
            "critic_v_std": round(float(v_base.std()), 5),
            "policy_probs": {
                "brf_30_to_40": _probe_prob(idx_brf30, 6, pl_p1, brf30_slot, pm_p1_b),
                "brf_4x_to_42": _probe_prob(idx_brf4x, 7, pl_p2, brf4x_slot, pm_p2_b),
                "gz_03_to_04": _probe_prob(idx_gz03, 7, pl_p2, gz03_slot, pm_p2_b),
            },
            "raw_tower_ptr_logits_verb_p2": {
                "all_states_present_slots": {k: _stats_1d(pl_p2[m]) for k, m in cls_present.items()},
                "all_states_legal_p2_slots": {k: _stats_1d(pl_p2[m]) for k, m in cls_legal.items()},
                "gz03_legal_states_h2h": gz_h2h,
            },
            "critic_dv": critic_dv,
        }

    # Analyze harvested live R30-R42 mirror states
    if harvested_mirror:
        hm_obs = np.stack([x["obs"] for x in harvested_mirror], axis=0)
        hm_tm = np.stack([x["tm"] for x in harvested_mirror], axis=0)
        hm_pm = np.stack([x["pm"] for x in harvested_mirror], axis=0)
        hm_h = torch.cat([x["h_act"] for x in harvested_mirror], dim=1)
        hm_hc = torch.cat([x["hc"] for x in harvested_mirror], dim=1)
        hm_ms = torch.cat([x["map_summary"] for x in harvested_mirror], dim=0)
        c_mirror = _analyze_batch("mirror_r30_42_states", hm_obs, hm_tm, hm_pm, hm_ms, hm_h, hm_hc)
    else:
        c_mirror = {"label": "mirror_r30_42_states", "n_states": 0}

    # Analyze Mondrian 500 cash-ready archive snaps
    mondrian_snaps = [s for s in snaps_all if str(getattr(s, "map_slug", "")) == "mondrian"]
    env_m = btdb_env.VecOffsideEnv(
        data_dir, 1, 6, 42000, 26, 0.0, False, ["data/maps/mondrian.toml"], 0, True, False, 218470
    )
    env_m.set_disable_reserve(True)
    env_m.set_wait1_only(True)
    cf_m, _ = env_m.v5_oracle_table(V5_ORACLE_K_DEFAULT)
    ms_m1 = build_cand_map_summary(torch.from_numpy(cf_m).to(device=device, dtype=torch.float32)).to(device=device, dtype=torch.float32)

    m_obs_l, m_tm_l, m_pm_l = [], [], []
    o1_m = np.empty((1, V5_OBS_DIM), np.uint16)
    tm1_m = np.empty((1, V5_NUM_TYPES), np.bool_)
    pm1_m = np.empty((1, V5_NUM_PTR_TYPES), np.uint32)
    pb1_m = np.empty((1, 3, 2), np.uint64)
    mi1_m = np.zeros((1,), np.int64)
    for sn in mondrian_snaps:
        env_m.restore_env(0, sn)
        env_m.extract_obs_v5_into_bf16(o1_m, tm1_m, pm1_m, place_mode="oracle_ptr", cand_bits_p0=pb1_m, map_ids=mi1_m)
        m_obs_l.append(((o1_m[0].astype(np.uint32) << np.uint32(16)).view(np.float32)).copy())
        m_tm_l.append(tm1_m[0].copy())
        m_pm_l.append(pm1_m[0].copy())
    c_mondrian = _analyze_batch(
        "mondrian_cash_ready_500_snaps",
        np.stack(m_obs_l, axis=0),
        np.stack(m_tm_l, axis=0),
        np.stack(m_pm_l, axis=0),
        ms_m1.expand(len(mondrian_snaps), -1),
        None,
        None,
    )
    _log(
        f"[Mondrian500] P(30->40)={c_mondrian['policy_probs']['brf_30_to_40']['joint_p_pct']}% | "
        f"P(4x->42)={c_mondrian['policy_probs']['brf_4x_to_42']['joint_p_pct']}% | "
        f"P(03->04 GZ)={c_mondrian['policy_probs']['gz_03_to_04']['joint_p_pct']}% | "
        f"ace03_margin={c_mondrian['raw_tower_ptr_logits_verb_p2']['gz03_legal_states_h2h'].get('ace_minus_best_other_legal')} | "
        f"ace03_argmax={c_mondrian['raw_tower_ptr_logits_verb_p2']['gz03_legal_states_h2h'].get('pct_ace03_is_argmax')}%",
        log_file,
    )

    _write_json_atomic(
        out_json,
        {
            "schema": "v5_phase2_search_v5_endurance_and_ptr_probe_v1",
            "timestamp_utc": _utc_now(),
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "v5_ckpt": v5_ckpt,
            "mirror_192g": mirror_res,
            "long4_forks_160g_vs_bots": forks_160_res,
            "ptr_and_critic_probe": {
                "elapsed_s": round(time.perf_counter() - t_c0, 2),
                "mirror_r30_42_states": c_mirror,
                "mondrian_cash_ready_snaps": c_mondrian,
            },
        },
    )
    return 0


# =============================================================================
# STEP 6: Release Router Export & Graduation Scorecard
# =============================================================================

def export_s17_deploy_router(
    *,
    main_v5_ckpt: Path,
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

    off_node, off_mem = _build_single_route("offside", "offside", "main_s17_search_v5", main_v5_ckpt)
    def_node, def_mem = _build_single_route("default", "multimap", "main_s17_search_v5", main_v5_ckpt)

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
            "Phase-2 Search v5 66-map release router: main_s17_search_v5 across "
            + ("65 maps + main_c11 rescue route for indoor_pools (86% WR)." if enable_indoor_pools_rescue else "all 66 maps (single champion).")
        ),
        "routing_policy": {
            "exact_map_routes": exact_map_routes,
            "fallback_route": "default",
            "default_route_alias": "multimap",
            "indoor_pools_rescue_enabled": bool(enable_indoor_pools_rescue),
            "main_s17_search_v5_indoor_pools_wr_pct": round(float(indoor_pools_wr_pct), 2),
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
    _log(f"Exported deploy_router_s17_release -> {out_path} | smoke={smoke}", campaign_log)
    return payload


def evaluate_dual_layer_scorecard(summary: Mapping[str, Any]) -> Dict[str, Any]:
    h2h = summary["direct_h2h"]
    mm = summary["multimap_eval"]["main_s17_search_v5"]
    off = summary["offside_eval"]["main_s17_search_v5"]
    l5a = summary["layer5a_audit_3seed_400u"]
    l5b = summary["layer5b_hard_mode0_redteam"]
    verdict_32 = l5a["official_verdict_68"]
    st = summary["training"]["main_s17_search_v5"]["search_telemetry"]
    v66_single = summary["verify_66map_search_v5"]
    v66_router = summary["deploy_router_s17"]["verify_66map"]
    diag_ab = summary["diagnostics_ab"]
    end_p = summary["endurance_and_ptr_probe"]

    # Gate 1: Direct H2H beats main_s16_search_v4 overall + beats v3 & Arm A
    vs_v4_mm = float(h2h["v5_vs_v4_mm24"]["wr_pct"])
    vs_v4_off = float(h2h["v5_vs_v4_off"]["wr_pct"])
    vs_v4_ood = float(h2h["v5_vs_v4_ood25"]["wr_pct"])
    vs_v4_l4_r1 = float(h2h["v5_vs_v4_long4_42k_r1"]["wr_pct"])
    vs_v4_l4_fk = float(h2h["v5_vs_v4_long4_42k_forks"]["wr_pct"])
    vs_v3_mm = float(h2h["v5_vs_v3_mm24"]["wr_pct"])
    vs_v3_off = float(h2h["v5_vs_v3_off"]["wr_pct"])
    vs_a_mm = float(h2h["v5_vs_arm_a_mm24"]["wr_pct"])
    vs_a_off = float(h2h["v5_vs_arm_a_off"]["wr_pct"])

    beats_v4 = (
        vs_v4_l4_r1 > 50.0
        and 0.5 * (vs_v4_mm + vs_v4_off) >= 50.0
        and min(vs_v4_mm, vs_v4_off) >= 47.0
        and ((vs_v4_mm + vs_v4_off + vs_v4_ood + vs_v4_l4_r1) / 4.0) > 52.0
    )
    beats_v3 = 0.5 * (vs_v3_mm + vs_v3_off) >= 50.0 and min(vs_v3_mm, vs_v3_off) >= 48.0
    beats_a = 0.5 * (vs_a_mm + vs_a_off) >= 55.0 and min(vs_a_mm, vs_a_off) >= 50.0
    g1_pass = bool(beats_v4 and beats_v3 and beats_a)

    # Gate 2A: Official 32-attacker single-policy verdict (<= 68%)
    g2a_pass = bool(verdict_32.get("passed", False))

    # Gate 2B: Layer 5B Hard mode=0 Red-Team breakers (both <= 68% vs v4's 71.75% & 84.00%!)
    rt_off_wr = float(l5b["exploiters"]["redteam_off100_s3_rush"]["best_wr_pct"])
    rt_l4_wr = float(l5b["exploiters"]["redteam_long4_endurance"]["best_wr_pct"])
    rt_l4_fk_wr = float(l5b["exploiters"]["redteam_long4_endurance"]["long4_forks_160g"]["wr_pct"])
    g2b_pass = bool(rt_off_wr <= 68.0 and rt_l4_wr <= 68.0)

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

    # Gate 4: Mechanistic + Search v5 + 66-map CPU Live Verify
    mond_p = end_p["ptr_and_critic_probe"]["mondrian_cash_ready_snaps"]
    brf_dv = float(diag_ab["check1c_mondrian_brf30_gz03_critic_dv"]["brf_30_to_40"]["models"]["main_s17_search_v5"]["dV_net"]["mean"])
    pre20_01_dv = float(diag_ab["check1_critic_dv_offside"]["models"]["main_s17_search_v5"]["farm_00_to_01"]["dV_net"]["mean"])
    gz_p_joint = float(mond_p["policy_probs"]["gz_03_to_04"]["joint_p_pct"] or 0.0)
    brf30_p_joint = float(mond_p["policy_probs"]["brf_30_to_40"]["joint_p_pct"] or 0.0)
    brf42_p_joint = float(mond_p["policy_probs"]["brf_4x_to_42"]["joint_p_pct"] or 0.0)
    g4_search = (
        int(st.get("count", 0)) > 0
        and float(st.get("q_spread_mean_avg", 0.0)) > 0.02
        and float(st.get("kl_after_avg", 99.0)) < float(st.get("kl_before_avg", 0.0))
        and int(st.get("nan_lines", 1)) == 0
    )
    g4_live = bool(v66_single.get("all_passed", False) and v66_router.get("all_passed", False))
    g4_pass = bool(brf_dv > 0.0 and g4_search and g4_live)

    # Promotion criterion for updating btdb_live/run_live.py default:
    # Beats main_s16_search_v4 + passes official 32-attacker verdict (<=68%) + zero core regressions + 66/66 live verify PASS
    promote_live_default = bool(g1_pass and g2a_pass and g3_pass and g4_live and int(st.get("nan_lines", 1)) == 0)

    return {
        "gate1_direct_h2h": {
            "passed": g1_pass,
            "beats_v4": beats_v4,
            "beats_v3": beats_v3,
            "beats_arm_a": beats_a,
            "v5_vs_v4_mm24": vs_v4_mm,
            "v5_vs_v4_off": vs_v4_off,
            "v5_vs_v4_ood25": vs_v4_ood,
            "v5_vs_v4_long4_42k_r1": vs_v4_l4_r1,
            "v5_vs_v4_long4_42k_forks": vs_v4_l4_fk,
            "v5_vs_v3_mm24": vs_v3_mm,
            "v5_vs_v3_off": vs_v3_off,
            "v5_vs_arm_a_mm24": vs_a_mm,
            "v5_vs_arm_a_off": vs_a_off,
        },
        "gate2a_official_32_attacker_verdict": {
            "passed": g2a_pass,
            "status": str(verdict_32.get("status", "FAIL")),
            "effective_worst_attacker_wr": float(verdict_32.get("effective_worst_attacker_wr", 100.0)),
            "effective_worst_attacker_name": str(verdict_32.get("effective_worst_attacker_name", "")),
            "fresh_3seed_mm24_worst": float(l5a["mm24_worst_wr"]),
            "fresh_3seed_offside_worst": float(l5a["offside_worst_wr"]),
        },
        "gate2b_hard_mode0_redteam": {
            "passed": g2b_pass,
            "redteam_off100_s3_rush_wr": rt_off_wr,
            "redteam_long4_endurance_r1_wr": rt_l4_wr,
            "redteam_long4_endurance_forks_wr": rt_l4_fk_wr,
            "v4_ref_off100_s3_rush_wr": 71.75,
            "v4_ref_long4_endurance_r1_wr": 84.00,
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
    ap = argparse.ArgumentParser(description="Phase-2 Search v5 Training & Dual-Layer Certification Orchestrator.")
    ap.add_argument("--ckpt-root", type=str, default="checkpoints_phase2_v5")
    ap.add_argument("--log-root", type=str, default="logs/phase2_search_v5")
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

    v4_ckpt = REPO_ROOT / V4_CKPT_REL
    v3_ckpt = REPO_ROOT / V3_CKPT_REL
    arm_a_ckpt = REPO_ROOT / ARM_A_U422_REL
    main_c11 = REPO_ROOT / MAIN_C11_REL
    cross_init = REPO_ROOT / CROSS_INIT_REL
    rush_init = REPO_ROOT / RUSH_INIT_REL
    long4_arch = REPO_ROOT / LONG4_ARCHIVE_REL
    for req_p in (v4_ckpt, v3_ckpt, main_c11, cross_init, rush_init, long4_arch):
        if not req_p.is_file():
            raise FileNotFoundError(f"Required input missing: {req_p}")

    # =========================================================================
    # STEP 0 — Disk Check, Pools, Fork Schedule & PFSP Priors
    # =========================================================================
    step0 = setup_step0(ckpt_root=ckpt_root, log_root=log_root, campaign_log=campaign_log, data_dir=args.data_dir)
    slot_paths: List[str] = step0["slot_paths"]
    unique_paths: List[str] = step0["unique_paths"]
    pool_29_dir = Path(step0["pool_29_dir"])
    pool_29_names: List[str] = step0["pool_29_names"]
    pool_22_dir = Path(step0["pool_22_dir"])
    pool_22_names: List[str] = step0["pool_22_names"]
    pfsp_init_path = Path(step0["pfsp_init_path"])
    fork_v5_path = Path(step0["fork_v5_path"])
    rt_fork_path = Path(step0["rt_fork_path"])

    offside_map = resolve_map_paths(["offside"], maps_dir=str(Path(args.data_dir) / "maps"))
    ood25_paths = resolve_map_paths(OOD25, maps_dir=str(Path(args.data_dir) / "maps"))
    long4_paths = resolve_map_paths(LONG_ENDURANCE_MAPS, maps_dir=str(Path(args.data_dir) / "maps"))

    train_dir = ckpt_root / "main_s17_run"
    train_log = log_root / "train_main_s17_search_v5.log"
    main_v5_release = ckpt_root / "main_s17_search_v5.pt"

    train_cmd = build_train_search_v5_cmd(
        slot_paths=slot_paths,
        init_ckpt=v4_ckpt,
        pool_22_dir=pool_22_dir,
        pfsp_init_path=pfsp_init_path,
        fork_v5_path=fork_v5_path,
        save_dir=train_dir,
        log_file=train_log,
        data_dir=args.data_dir,
    )

    if args.dry_run:
        assert len(pool_29_names) == 29
        assert len(pool_22_names) == 22
        assert len(step0["leak_audit"]["offending_slugs"]) == 0
        assert "--forbid-subbrf-farm-p2" not in train_cmd
        assert "--reset-critic-farm-inc-res-only" in train_cmd
        assert "--reset-ace-p2-crater-lift" in train_cmd
        assert "--search-probe-ptr" in train_cmd
        assert "--pfsp-init-weights-json" in train_cmd
        assert abs(sum(step0["weights_off"].values()) - 1.0) < 1e-6
        assert abs(sum(step0["weights_l4"].values()) - 1.0) < 1e-6
        assert abs(sum(step0["weights_mm"].values()) - 1.0) < 1e-6
        assert abs(sum(step0["weights_pooled"].values()) - 1.0) < 1e-6
        print(json.dumps({
            "dry_run": "PASS",
            "c_free_gb": step0["c_free_gb_start"],
            "pool_29_count": len(pool_29_names),
            "pool_22_count": len(pool_22_names),
            "pool_22_names": pool_22_names,
            "excluded_7": list(DEAD_7_EXCLUDED),
            "arm_a_present": arm_a_ckpt.is_file(),
            "pfsp_init_path": str(pfsp_init_path),
            "fork_v5_path": str(fork_v5_path),
            "top3_off": sorted(step0["weights_off"].items(), key=lambda kv: kv[1], reverse=True)[:3],
            "top3_l4": sorted(step0["weights_l4"].items(), key=lambda kv: kv[1], reverse=True)[:3],
            "top3_mm": sorted(step0["weights_mm"].items(), key=lambda kv: kv[1], reverse=True)[:3],
            "train_cmd": train_cmd,
        }, indent=2))
        return 0

    _mark_done(log_root, "step0_setup", {"c_free_gb": step0["c_free_gb_start"], "pool_29": 29, "pool_22": 22})

    # =========================================================================
    # STEP 1 — Train checkpoints_phase2_v5/main_s17_search_v5.pt (450u)
    # =========================================================================
    train_meta_path = log_root / "train_meta.json"
    train_meta: Dict[str, Any] = json.loads(train_meta_path.read_text(encoding="utf-8")) if train_meta_path.is_file() else {}
    if not _done_marker(log_root, "step1_train").is_file() or not main_v5_release.is_file():
        _log("=== STEP 1: Training main_s17_search_v5 (450u, mode=35, max_ticks=42000, Search v5 + 3-Regime PFSP) ===", campaign_log)
        t_wall = _run_cmd(train_cmd, label="train:main_s17_search_v5")
        src_final = train_dir / "ckpt_u450.pt"
        if not src_final.is_file():
            src_final = train_dir / "latest.pt"
        if not src_final.is_file():
            raise FileNotFoundError(f"Expected final checkpoint missing in {train_dir}")
        shutil.copy2(src_final, main_v5_release)
        train_meta["main_s17_search_v5"] = {
            "updates": 450,
            "wall_s": t_wall,
            "completed_utc": _utc_now(),
            "init_ckpt": V4_CKPT_REL,
            "source_ckpt": str(src_final),
            "release_ckpt": str(main_v5_release),
            "log_file": str(train_log),
            "metrics_jsonl": str(train_dir / "train_metrics.jsonl"),
        }
        _write_json_atomic(train_meta_path, train_meta)
        _mark_done(log_root, "step1_train", {"wall_s": t_wall, "release_ckpt": str(main_v5_release)})

    search_telem = parse_search_v5_telemetry(train_log, metrics_jsonl=(train_dir / "train_metrics.jsonl"))
    train_meta.setdefault("main_s17_search_v5", {})["search_telemetry"] = search_telem
    train_meta["main_s17_search_v5"]["nan_lines"] = search_telem["nan_lines"]
    _write_json_atomic(train_meta_path, train_meta)
    _log(
        f"Step 1 complete: wall={train_meta['main_s17_search_v5'].get('wall_s')}s | "
        f"search_rounds={search_telem['count']} | Q_spread={search_telem.get('q_spread_mean_avg')} "
        f"(max {search_telem.get('q_spread_max_overall')}) | "
        f"KL={search_telem.get('kl_before_avg')}->{search_telem.get('kl_after_avg')} | "
        f"PtrKL={search_telem.get('ptr_kl_before_avg')}->{search_telem.get('ptr_kl_after_avg')} | "
        f"n_ptr_targets={search_telem.get('n_ptr_targets_total')} (mean {search_telem.get('n_ptr_targets_mean')}) | "
        f"unique_maps={search_telem.get('mean_unique_maps')} | NaNs={search_telem['nan_lines']} | "
        f"pure_r1_tail={search_telem.get('pure_r1_tail_u250_450')}",
        campaign_log,
    )
    if search_telem["nan_lines"] != 0:
        raise RuntimeError(f"Non-zero NaN lines ({search_telem['nan_lines']}) detected in {train_log}!")

    # =========================================================================
    # STEP 2 — Direct H2H Superiority
    # =========================================================================
    direct_h2h_path = log_root / "direct_h2h.json"
    if _done_marker(log_root, "step2_direct_h2h").is_file() and direct_h2h_path.is_file():
        direct_h2h = json.loads(direct_h2h_path.read_text(encoding="utf-8"))
    else:
        _log("=== STEP 2: Direct Mirrored H2H (vs main_s16_search_v4, main_s15_search_v3, Arm A u422) ===", campaign_log)
        direct_pairs: List[Dict[str, Any]] = [
            {"label": "v5_vs_v4_mm24", "ckpt_a": str(main_v5_release), "ckpt_b": str(v4_ckpt), "map_paths": list(unique_paths), "n_games": 240, "batch_size": 120, "max_ticks": 28000, "seed": SEED_V5 + 101},
            {"label": "v5_vs_v4_off", "ckpt_a": str(main_v5_release), "ckpt_b": str(v4_ckpt), "map_paths": list(offside_map), "n_games": 200, "batch_size": 100, "max_ticks": 28000, "seed": SEED_V5 + 102},
            {"label": "v5_vs_v4_ood25", "ckpt_a": str(main_v5_release), "ckpt_b": str(v4_ckpt), "map_paths": list(ood25_paths), "n_games": 250, "batch_size": 125, "max_ticks": 28000, "seed": SEED_V5 + 103},
            {"label": "v5_vs_v4_long4_42k_r1", "ckpt_a": str(main_v5_release), "ckpt_b": str(v4_ckpt), "map_paths": list(long4_paths), "n_games": 200, "batch_size": 100, "max_ticks": 42000, "seed": SEED_V5 + 104},
            {"label": "v5_vs_v3_mm24", "ckpt_a": str(main_v5_release), "ckpt_b": str(v3_ckpt), "map_paths": list(unique_paths), "n_games": 120, "batch_size": 120, "max_ticks": 28000, "seed": SEED_V5 + 105},
            {"label": "v5_vs_v3_off", "ckpt_a": str(main_v5_release), "ckpt_b": str(v3_ckpt), "map_paths": list(offside_map), "n_games": 100, "batch_size": 100, "max_ticks": 28000, "seed": SEED_V5 + 106},
        ]
        if arm_a_ckpt.is_file():
            direct_pairs.extend([
                {"label": "v5_vs_arm_a_mm24", "ckpt_a": str(main_v5_release), "ckpt_b": str(arm_a_ckpt), "map_paths": list(unique_paths), "n_games": 120, "batch_size": 120, "max_ticks": 28000, "seed": SEED_V5 + 107},
                {"label": "v5_vs_arm_a_off", "ckpt_a": str(main_v5_release), "ckpt_b": str(arm_a_ckpt), "map_paths": list(offside_map), "n_games": 100, "batch_size": 100, "max_ticks": 28000, "seed": SEED_V5 + 108},
            ])
        fork_pairs = [{
            "label": "v5_vs_v4_long4_42k_forks",
            "ckpt_a": str(main_v5_release),
            "ckpt_b": str(v4_ckpt),
            "archive": str(long4_arch),
            "snaps_per_map": 20,  # 20 x 4 maps x 2 seats = 160g
            "max_ticks": 42000,
            "seed": SEED_V5 + 109,
        }]
        res_p, res_f = run_h2h_chunked(
            direct_pairs, work_dir=log_root / "h2h", tag="direct_v5",
            fork_h2h_pairs=fork_pairs, data_dir=args.data_dir, log_file=campaign_log,
        )
        direct_h2h = {**res_p, **res_f}
        _write_json_atomic(direct_h2h_path, direct_h2h)
        _mark_done(log_root, "step2_direct_h2h", {"keys": list(direct_h2h.keys())})

    _log(
        f"Step 2 Direct H2H: vs v4 mm24={direct_h2h['v5_vs_v4_mm24']['wr_pct']:.2f}% "
        f"off={direct_h2h['v5_vs_v4_off']['wr_pct']:.2f}% ood25={direct_h2h['v5_vs_v4_ood25']['wr_pct']:.2f}% "
        f"L4_42k_R1={direct_h2h['v5_vs_v4_long4_42k_r1']['wr_pct']:.2f}% "
        f"L4_42k_Forks={direct_h2h['v5_vs_v4_long4_42k_forks']['wr_pct']:.2f}% | "
        f"vs v3 mm24={direct_h2h['v5_vs_v3_mm24']['wr_pct']:.2f}% off={direct_h2h['v5_vs_v3_off']['wr_pct']:.2f}% | "
        f"vs ArmA mm24={direct_h2h.get('v5_vs_arm_a_mm24', {}).get('wr_pct', -1):.2f}% "
        f"off={direct_h2h.get('v5_vs_arm_a_off', {}).get('wr_pct', -1):.2f}%",
        campaign_log,
    )

    # =========================================================================
    # STEP 3 — Core Benchmarks (TRAIN_R14 + OOD25 + Offside Full 9,800g)
    # =========================================================================
    mm_json_path = log_root / "eval_multimap_search_v5.json"
    if not _done_marker(log_root, "step3a_multimap").is_file() or not mm_json_path.is_file():
        _log("=== STEP 3A: TRAIN_R14 + OOD25 (--ood-games 50, --max-ticks 28000) ===", campaign_log)
        _run_cmd(
            [
                PY_EXE, str(REPO_ROOT / "scripts" / "eval_r14_multimap_suite.py"),
                "--ckpts", f"main_s17_search_v5={main_v5_release}",
                "--suites", "train_r14,ood25",
                "--ood-games", "50",
                "--batch-size", "128",
                "--max-ticks", "28000",
                "--data-dir", args.data_dir,
                "--seed", str(SEED_V5 + 201),
                "--out-json", str(mm_json_path),
                "--out-md", str(log_root / "eval_multimap_search_v5.md"),
            ],
            log_path=log_root / "eval_multimap_search_v5.log",
            label="multimap:main_s17_search_v5",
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

    off_json_path = log_root / "eval_offside_full_search_v5.json"
    if not _done_marker(log_root, "step3b_offside_full").is_file() or not off_json_path.is_file():
        _log("=== STEP 3B: Offside Full Acceptance Suite (--tier full, 9,800g, --max-ticks 28000) ===", campaign_log)
        _run_cmd(
            [
                PY_EXE, str(REPO_ROOT / "scripts" / "eval_offside_farm_suite.py"),
                "--ckpt", str(main_v5_release),
                "--tier", "full",
                "--max-ticks", "28000",
                "--data-dir", args.data_dir,
                "--seed", str(SEED_V5 + 301),
                "--out-json", str(off_json_path),
                "--out-md", str(log_root / "eval_offside_full_search_v5.md"),
            ],
            log_path=log_root / "eval_offside_full_search_v5.log",
            label="offside_full:main_s17_search_v5",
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
    # STEP 4A — Full pool_29_eval Regression + Long-4 42k vs frozen long4_endurance
    # =========================================================================
    pool29_path = log_root / "pool29_h2h.json"
    if _done_marker(log_root, "step4a_pool29").is_file() and pool29_path.is_file():
        pool29_h2h = json.loads(pool29_path.read_text(encoding="utf-8"))
    else:
        _log("=== STEP 4A: Full pool_29_eval H2H (29 Offside, 200g vs top rushers, top-10+ MM24, 200g L4@42k vs long4_endurance) ===", campaign_log)
        off_pairs = []
        for i, nm in enumerate(pool_29_names):
            ng = 200 if nm in ("off100_s3_rush", "audit_s3_rush_s16") else 100
            off_pairs.append({
                "label": nm,
                "ckpt_a": str(pool_29_dir / f"{nm}.pt"),
                "ckpt_b": str(main_v5_release),
                "map_paths": list(offside_map),
                "n_games": ng,
                "batch_size": 100,
                "max_ticks": 28000,
                "seed": SEED_V5 + 400 + i,
            })
        off_res, _ = run_h2h_chunked(
            off_pairs, work_dir=log_root / "h2h", tag="pool29_off", data_dir=args.data_dir, log_file=campaign_log
        )
        off_wrs = {nm: round(float(r["wr_pct"]), 2) for nm, r in off_res.items()}
        top6_off = [nm for nm, _ in sorted(off_wrs.items(), key=lambda kv: kv[1], reverse=True)[:6]]
        mm_targets = [nm for nm in dict.fromkeys(list(TOP_MM_THREATS_MANDATORY) + top6_off) if nm in pool_29_names]
        mm_pairs = [
            {
                "label": nm,
                "ckpt_a": str(pool_29_dir / f"{nm}.pt"),
                "ckpt_b": str(main_v5_release),
                "map_paths": list(unique_paths),
                "n_games": 120,
                "batch_size": 120,
                "max_ticks": 28000,
                "seed": SEED_V5 + 500 + i,
            }
            for i, nm in enumerate(mm_targets)
        ]
        # Add 200g Long-4 @ 42k vs frozen long4_endurance in same worker pass
        mm_pairs.append({
            "label": "__long4_42k_vs_frozen_long4_endurance__",
            "ckpt_a": str(pool_29_dir / "long4_endurance.pt"),
            "ckpt_b": str(main_v5_release),
            "map_paths": list(long4_paths),
            "n_games": 200,
            "batch_size": 100,
            "max_ticks": 42000,
            "seed": SEED_V5 + 599,
        })
        mm_res_all, _ = run_h2h_chunked(
            mm_pairs, work_dir=log_root / "h2h", tag="pool29_mm_l4", data_dir=args.data_dir, log_file=campaign_log
        )
        l4_vs_frozen = mm_res_all.pop("__long4_42k_vs_frozen_long4_endurance__")
        mm_wrs = {nm: round(float(r["wr_pct"]), 2) for nm, r in mm_res_all.items()}
        worst_off_nm = max(off_wrs, key=lambda k: off_wrs[k])
        worst_mm_nm = max(mm_wrs, key=lambda k: mm_wrs[k]) if mm_wrs else ""
        pool29_h2h = {
            "pool_count": len(pool_29_names),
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
            "long4_42k_vs_frozen_long4_endurance": l4_vs_frozen,
        }
        _write_json_atomic(pool29_path, pool29_h2h)
        _mark_done(log_root, "step4a_pool29", {"offside_max_wr": pool29_h2h["offside_max_wr"], "l4_frozen_wr": l4_vs_frozen["wr_pct"]})

    _log(
        f"Step 4A Pool-29: Offside max={pool29_h2h['offside_max_wr']:.2f}% ({pool29_h2h['offside_worst_opp']}), "
        f"off100_s3_rush={pool29_h2h['offside_wrs'].get('off100_s3_rush', -1):.2f}%, "
        f"audit_s3_rush_s16={pool29_h2h['offside_wrs'].get('audit_s3_rush_s16', -1):.2f}%, "
        f"mean={pool29_h2h['offside_mean_wr']:.2f}% | "
        f"MM24 max={pool29_h2h['mm24_max_wr']:.2f}% ({pool29_h2h['mm24_worst_opp']}) | "
        f"Frozen long4_endurance on L4@42k={pool29_h2h['long4_42k_vs_frozen_long4_endurance']['wr_pct']:.2f}% "
        f"({pool29_h2h['long4_42k_vs_frozen_long4_endurance']['wdl']})",
        campaign_log,
    )

    # =========================================================================
    # STEP 4B — Mechanistic Diagnostics (Offside A_pre20/R7 Critic + Mondrian Ptr + 160g Forks + 192g Mirror)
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
                "main_s15_search_v3": str(v3_ckpt),
                "main_s16_search_v4": str(v4_ckpt),
                "main_s17_search_v5": str(main_v5_release),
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
            "v5_ckpt": str(main_v5_release),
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
    # STEP 5A — Standard 3-Seed x 400u mode=28 Exploitability Audit
    # =========================================================================
    target_v5_dir = ckpt_root / "target_main_s17_search_v5"
    target_v5_dir.mkdir(parents=True, exist_ok=True)
    for old in target_v5_dir.glob("*.pt"):
        if old.name != "main_s17_search_v5.pt":
            old.unlink()
    _link_or_copy(main_v5_release, target_v5_dir / "main_s17_search_v5.pt")

    audit_path = log_root / "layer5a_audit_3seed_400u.json"
    if _done_marker(log_root, "step5a_audit").is_file() and audit_path.is_file():
        layer5a_audit = json.loads(audit_path.read_text(encoding="utf-8"))
    else:
        _log("=== STEP 5A: Layer 5A Standard 3-Seed x 400u mode=28 Audit (s1_main, s2_cross, s3_rush) ===", campaign_log)
        audit_specs: Tuple[Tuple[str, Path, bool, int], ...] = (
            ("s1_main", main_v5_release, True, AUDIT_SEEDS_BASE + 0),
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
                    "--run-name", f"p2v5_audit_{s_nm}",
                    "--init-ckpt", str(s_init),
                    "--league-dir", str(target_v5_dir),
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
                    "ckpt_b": str(main_v5_release),
                    "map_paths": list(unique_paths),
                    "n_games": 200,
                    "batch_size": 100,
                    "max_ticks": 28000,
                    "seed": SEED_V5 + 2000 + s_i * 100 + (u // 100),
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
                "ckpt_b": str(main_v5_release),
                "map_paths": list(offside_map),
                "n_games": 200,
                "batch_size": 100,
                "max_ticks": 28000,
                "seed": SEED_V5 + 2500 + s_i,
            })

        off_h2h, _ = run_h2h_chunked(
            off_jobs, work_dir=log_root / "h2h", tag="audit5a_offside", data_dir=args.data_dir, log_file=campaign_log
        )
        fresh_off_wrs: Dict[str, float] = {}
        for s_nm, r_o in off_h2h.items():
            per_seed[s_nm]["best_offside"] = r_o
            per_seed[s_nm]["best_offside_wr"] = round(float(r_o["wr_pct"]), 2)
            fresh_off_wrs[s_nm] = round(float(r_o["wr_pct"]), 2)

        # Official verdict over ALL 29 + 3 = 32 attackers!
        combined_known_off_wrs: Dict[str, float] = dict(pool29_h2h["offside_wrs"])
        for s_nm, w_off_f in fresh_off_wrs.items():
            combined_known_off_wrs[f"audit_{s_nm}_s17_offside"] = w_off_f

        official_verdict_68 = evaluate_single_policy_verdict(
            known_pool_attacker_wrs=combined_known_off_wrs,
            fresh_exploiter_wrs=fresh_mm_wrs,
            threshold=68.0,
            policy_name="main_s17_search_v5",
            wr_unit="pct",
            require_known_pool=True,
            min_fresh_seeds=3,
        )
        offside_only_verdict_68 = evaluate_single_policy_verdict(
            known_pool_attacker_wrs=dict(pool29_h2h["offside_wrs"]),
            fresh_exploiter_wrs=fresh_off_wrs,
            threshold=68.0,
            policy_name="main_s17_search_v5_offside",
            wr_unit="pct",
            require_known_pool=True,
            min_fresh_seeds=3,
        )
        mm_bests = [per_seed[s]["best_mm24_wr"] for s, _, _, _ in audit_specs]
        off_bests = [per_seed[s]["best_offside_wr"] for s, _, _, _ in audit_specs]
        layer5a_audit = {
            "updates_per_seed": 400,
            "iterates": [f"u{u}" for u in ITERATES],
            "seeds": per_seed,
            "mm24_worst_wr": round(max(mm_bests), 2),
            "mm24_mean_wr": round(sum(mm_bests) / len(mm_bests), 2),
            "offside_worst_wr": round(max(off_bests), 2),
            "offside_mean_wr": round(sum(off_bests) / len(off_bests), 2),
            "official_verdict_68": official_verdict_68,
            "offside_only_verdict_68": offside_only_verdict_68,
        }
        _write_json_atomic(audit_path, layer5a_audit)
        _mark_done(log_root, "step5a_audit", {"status": official_verdict_68["status"], "eff_worst": official_verdict_68["effective_worst_attacker_wr"]})

    _log(
        f"Step 5A (32 Attackers): 24m worst={layer5a_audit['mm24_worst_wr']:.2f}% (mean {layer5a_audit['mm24_mean_wr']:.2f}%) | "
        f"Offside worst={layer5a_audit['offside_worst_wr']:.2f}% (mean {layer5a_audit['offside_mean_wr']:.2f}%) | "
        f"Official Verdict (<=68%): {layer5a_audit['official_verdict_68']['status']} "
        f"(eff_worst={layer5a_audit['official_verdict_68']['effective_worst_attacker_wr']:.2f}% via "
        f"{layer5a_audit['official_verdict_68']['effective_worst_attacker_name']})",
        campaign_log,
    )

    # =========================================================================
    # STEP 5B — Hard mode=0 (512/512 Pure vs v5, ZERO Bots) Specialist Red-Team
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
                    name=nm,
                    map_paths=sp["map_paths"],
                    max_ticks=sp["max_ticks"],
                    init_ckpt=sp["init_ckpt"],
                    target_dir=target_v5_dir,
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
                        "ckpt_b": str(main_v5_release),
                        "map_paths": list(sp["eval_maps"]),
                        "n_games": 200,
                        "batch_size": 100,
                        "max_ticks": int(sp["eval_max_ticks"]),
                        "seed": SEED_V5 + 3000 + sp_i * 100 + (u // 100),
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
                            "ckpt_b": str(main_v5_release),
                            "archive": str(long4_arch),
                            "snaps_per_map": 20,
                            "max_ticks": 42000,
                            "seed": SEED_V5 + 3500,
                        }],
                        data_dir=args.data_dir,
                        log_file=campaign_log,
                    )
                    fork_160_res = f_res[f"{nm}_{best_it}_long4_forks_160g"]
                    _log(
                        f"[{nm}] 160g Long-4 Forks ({best_it} vs v5): WR={fork_160_res['wr_pct']:.2f}% "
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
        f"(vs v4 71.75%) | long4_endurance R1={layer5b_rt['exploiters']['redteam_long4_endurance']['best_wr_pct']:.2f}% "
        f"(vs v4 84.00%), Forks={layer5b_rt['exploiters']['redteam_long4_endurance']['long4_forks_160g']['wr_pct']:.2f}% "
        f"(vs v4 60.31%)",
        campaign_log,
    )

    # =========================================================================
    # STEP 6 — Release Router, 66/66 CPU Verify, Disk Cleanup & Summary
    # =========================================================================
    router_json_path = log_root / "deploy_router_s17_release.json"
    enable_ip_rescue = bool(indoor_pools_wr < 80.0)
    router_meta = export_s17_deploy_router(
        main_v5_ckpt=main_v5_release,
        indoor_pools_rescue_ckpt=main_c11,
        out_path=router_json_path,
        indoor_pools_wr_pct=indoor_pools_wr,
        enable_indoor_pools_rescue=enable_ip_rescue,
        campaign_log=campaign_log,
    )

    verify_v5_path = log_root / "verify_66map_search_v5.json"
    if not _done_marker(log_root, "step6_verify_single").is_file() or not verify_v5_path.is_file():
        _log("=== STEP 6A: 66-Map btdb_live CPU Release Verification (main_s17_search_v5.pt) ===", campaign_log)
        _run_cmd(
            [
                PY_EXE, str(REPO_ROOT / "scripts" / "verify_btdb_live_release.py"),
                "--v5-ckpt", str(main_v5_release),
                "--ticks-per-map", "10",
                "--out-json", str(verify_v5_path),
            ],
            log_path=log_root / "verify_66map_search_v5.log",
            label="verify_66map:main_s17_search_v5",
            extra_env={"CUDA_VISIBLE_DEVICES": ""},
        )
        _mark_done(log_root, "step6_verify_single", {"out_json": str(verify_v5_path)})
    verify_v5_summary = _pack_verify("main_s17_search_v5", str(main_v5_release), verify_v5_path)

    verify_router_path = log_root / "verify_66map_router_s17.json"
    if not _done_marker(log_root, "step6_verify_router").is_file() or not verify_router_path.is_file():
        _log("=== STEP 6B: 66-Map btdb_live CPU Release Verification (deploy_router_s17_release.json) ===", campaign_log)
        _run_cmd(
            [
                PY_EXE, str(REPO_ROOT / "scripts" / "verify_btdb_live_release.py"),
                "--v5-ensemble-json", str(router_json_path),
                "--ticks-per-map", "10",
                "--out-json", str(verify_router_path),
            ],
            log_path=log_root / "verify_66map_router_s17.log",
            label="verify_66map:router_s17",
            extra_env={"CUDA_VISIBLE_DEVICES": ""},
        )
        _mark_done(log_root, "step6_verify_router", {"out_json": str(verify_router_path)})
    verify_router_summary = _pack_verify("deploy_router_s17_release", str(router_json_path), verify_router_path)

    _log(
        f"Step 6 Verify: single all_passed={verify_v5_summary['all_passed']} (p50={verify_v5_summary['g2_bench_66']['p50_ms']}ms) | "
        f"router all_passed={verify_router_summary['all_passed']} (p50={verify_router_summary['g2_bench_66']['p50_ms']}ms)",
        campaign_log,
    )

    # Disk cleanup: prune intermediates inside main_s17_run, audit_*, redteam_*, target_*
    pruned_files, pruned_bytes = 0, 0
    if not args.skip_prune:
        if target_v5_dir.is_dir():
            for f in target_v5_dir.rglob("*"):
                if f.is_file():
                    pruned_files += 1
                    pruned_bytes += f.stat().st_size
            shutil.rmtree(target_v5_dir, ignore_errors=True)
        # Prune main_s17_run checkpoints (main_s17_search_v5.pt is already saved at top level)
        if train_dir.is_dir() and main_v5_release.is_file():
            for pat in ("ckpt_u*.pt", "latest.pt"):
                for f in train_dir.glob(pat):
                    pruned_files += 1
                    pruned_bytes += f.stat().st_size
                    f.unlink()
        # Prune audit_* and redteam_* intermediates keeping ONLY best.pt (and train_metrics.jsonl)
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
        "schema": "v5_phase2_search_v5_graduation_v1",
        "timestamp_utc": _utc_now(),
        "total_wall_s": total_wall_s,
        "seed": SEED_V5,
        "init_ckpt": V4_CKPT_REL,
        "release_ckpt": "checkpoints_phase2_v5/main_s17_search_v5.pt",
        "step0_setup": {
            "c_free_gb_start": step0["c_free_gb_start"],
            "pool_29_count": len(pool_29_names),
            "pool_29_names": pool_29_names,
            "pool_22_count": len(pool_22_names),
            "pool_22_names": pool_22_names,
            "excluded_7": list(DEAD_7_EXCLUDED),
            "ood25_leakage": len(step0["leak_audit"]["offending_slugs"]),
            "pfsp_init_path": str(pfsp_init_path),
            "fork_v5_path": str(fork_v5_path),
            "weights_off": step0["weights_off"],
            "weights_l4": step0["weights_l4"],
            "weights_mm": step0["weights_mm"],
        },
        "training": train_meta,
        "direct_h2h": direct_h2h,
        "multimap_eval": {"main_s17_search_v5": mm_summary},
        "offside_eval": {"main_s17_search_v5": off_summary},
        "pool29_h2h": pool29_h2h,
        "diagnostics_ab": diagnostics_ab,
        "endurance_and_ptr_probe": endurance_probe,
        "layer5a_audit_3seed_400u": layer5a_audit,
        "layer5b_hard_mode0_redteam": layer5b_rt,
        "verify_66map_search_v5": verify_v5_summary,
        "deploy_router_s17": {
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
        f"=== PHASE-2 SEARCH V5 DUAL-LAYER CERTIFICATION COMPLETE === "
        f"wall={total_wall_s:.1f}s | G1(H2H)={sc['gate1_direct_h2h']['passed']} "
        f"G2A(32-atk)={sc['gate2a_official_32_attacker_verdict']['passed']} "
        f"G2B(HardRT)={sc['gate2b_hard_mode0_redteam']['passed']} "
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
