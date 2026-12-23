"""
Gate 1 — Replicate Step 0 & Unbundle Critic on Frozen `btdb-sim-v2026.3-gate0-frozen`.

Orchestrates:
  1. Fresh BC baselines (`bc_s2rF.pt` and `bc_s2rT.pt`) + n=400 DFA-4 scoreboard evals.
  2. Full 24-run unbundled 2x2x2 x 3-seed matrix (lambda=0.95):
       critic_arch in {detached_linear, separate_gru}
       vf_loss     in {mse, bce}
       sim2real    in {False, True}
       seed        in {101, 202, 303}
     with full CLI + stdout `.log` per run and immediate n=400 DFA-4 eval per checkpoint.
  3. Aggregation into `logs/gate1_unbundle/gate1_summary.md` & `gate1_summary.json`
     (per-seed + 3-seed mean+/-std, factorial decomposition, Gate 1 pass bar check).
  4. Mirror-balanced n=400 H2H check vs historical frozen rushers (`v2_c16`, `v3_latest`)
     into `logs/gate1_unbundle/gate1_h2h_rushers.md` & `.json`.

Supports resuming/skipping already-completed runs safely.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON_EXE = sys.executable

EXPECTED_SIM_HASH = "c582b611306ca3bf418d34dbd9ce485d7a9545d67c9a990f2fbcfbf752cf8228"
DFA4_BOTS = "ProFarm,Grandmaster,GreedyBot,FarmAllOut"

CKPT_ROOT = REPO_ROOT / "checkpoints_gate1"
LOG_ROOT = REPO_ROOT / "logs" / "gate1_unbundle"

HISTORICAL_RUSHERS = [
    REPO_ROOT / "checkpoints_spatial_offside_v2" / "spatial_offside_v2_c16.pt",
    REPO_ROOT / "checkpoints_spatial_offside_v3" / "spatial_latest.pt",
]

# Execution order: primary Gate 1 hypothesis cells first, then full factorial ablation
CELL_SPECS: List[Tuple[str, str, bool]] = [
    ("separate_gru", "bce", True),
    ("separate_gru", "bce", False),
    ("separate_gru", "mse", True),
    ("separate_gru", "mse", False),
    ("detached_linear", "bce", True),
    ("detached_linear", "bce", False),
    ("detached_linear", "mse", True),
    ("detached_linear", "mse", False),
]

DISPLAY_CELL_ORDER: List[Tuple[str, str, bool]] = [
    ("detached_linear", "mse", False),
    ("detached_linear", "mse", True),
    ("detached_linear", "bce", False),
    ("detached_linear", "bce", True),
    ("separate_gru", "mse", False),
    ("separate_gru", "mse", True),
    ("separate_gru", "bce", False),
    ("separate_gru", "bce", True),
]

SEEDS = [101, 202, 303]
TARGET_UPDATES = 225


def run_id_for(arch: str, vf_loss: str, sim2real: bool, seed: int) -> str:
    s2r_tag = "s2rT" if sim2real else "s2rF"
    return f"{arch}_{vf_loss}_{s2r_tag}_s{seed}"


def verify_frozen_sim() -> Tuple[str, str]:
    import btdb_env

    sim_ver = str(getattr(btdb_env, "SIM_PHYSICS_VERSION", "unknown"))
    sim_h = str(btdb_env.sim_hash("data", ["data/maps/offside.toml"]))
    if sim_h != EXPECTED_SIM_HASH:
        raise RuntimeError(
            f"Frozen sim_hash mismatch! Expected {EXPECTED_SIM_HASH}, got {sim_h} ({sim_ver})."
        )
    return sim_ver, sim_h


def _run_cmd(cmd: List[str], label: str) -> float:
    t0 = time.perf_counter()
    print(f"\n[RUN] {label}", flush=True)
    print(f"  CMD: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT))
    el = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed (rc={proc.returncode}) for {label} after {el:.1f}s")
    print(f"[DONE] {label} ({el:.1f}s)", flush=True)
    return el


def _ckpt_is_complete(ckpt_path: Path, expected_update: int) -> bool:
    if not ckpt_path.exists():
        return False
    try:
        import torch

        ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        upd = int(ck.get("update", -1))
        h = str(ck.get("sim_hash", ""))
        return upd == expected_update and h == EXPECTED_SIM_HASH
    except Exception:
        return False


def _eval_json_is_valid(eval_json: Path, expected_games: int = 400) -> bool:
    if not eval_json.exists():
        return False
    try:
        data = json.loads(eval_json.read_text(encoding="utf-8"))
        if data.get("env", {}).get("sim_hash") != EXPECTED_SIM_HASH:
            return False
        ckpts = data.get("checkpoints", [])
        if not ckpts:
            return False
        bots = ckpts[0].get("bots", {})
        for b in ("ProFarm", "Grandmaster", "GreedyBot", "FarmAllOut"):
            if b not in bots or int(bots[b].get("completed", 0)) < expected_games:
                return False
        return True
    except Exception:
        return False


def step1_bc_baselines(games: int, eval_seed: int, force: bool = False) -> Dict[str, Dict[str, Any]]:
    bc_results: Dict[str, Dict[str, Any]] = {}
    for sim2real in (False, True):
        s2r_tag = "s2rT" if sim2real else "s2rF"
        ckpt_path = CKPT_ROOT / f"bc_{s2r_tag}.pt"
        log_path = LOG_ROOT / f"bc_{s2r_tag}.log"
        eval_json = LOG_ROOT / f"eval_bc_{s2r_tag}.json"
        eval_md = LOG_ROOT / f"eval_bc_{s2r_tag}.md"

        if force or not _ckpt_is_complete(ckpt_path, expected_update=0):
            if log_path.exists():
                log_path.unlink()
            cmd = [
                PYTHON_EXE,
                "rl/train_spatial.py",
                "--bc-updates", "250",
                "--bc-envs", "512",
                "--rollout-steps", "128",
                "--bc-lr", "6e-4",
                "--bc-teacher", "grandmaster",
                "--bc-env-mode", "5",
                "--bc-save-path", str(ckpt_path.relative_to(REPO_ROOT)),
                "--updates", "0",
                "--eval-games", "0",
                "--seed", "42",
                "--log-file", str(log_path.relative_to(REPO_ROOT)),
            ]
            if sim2real:
                cmd.append("--sim2real")
            _run_cmd(cmd, f"BC baseline {s2r_tag}")
        else:
            print(f"[SKIP] BC checkpoint already complete: {ckpt_path}", flush=True)

        if force or not _eval_json_is_valid(eval_json, expected_games=games):
            eval_cmd = [
                PYTHON_EXE,
                "scripts/eval_spatial_scoreboard.py",
                "--ckpt", str(ckpt_path.relative_to(REPO_ROOT)),
                "--games", str(games),
                "--bots", DFA4_BOTS,
                "--seed", str(eval_seed),
                "--out-json", str(eval_json.relative_to(REPO_ROOT)),
                "--out-md", str(eval_md.relative_to(REPO_ROOT)),
            ]
            if sim2real:
                eval_cmd.append("--sim2real")
            _run_cmd(eval_cmd, f"Eval BC baseline {s2r_tag} (n={games})")
        else:
            print(f"[SKIP] BC eval already complete: {eval_json}", flush=True)

        bc_results[s2r_tag] = json.loads(eval_json.read_text(encoding="utf-8"))
    return bc_results


_UPD_LINE_RE = re.compile(
    r"upd=\s*(\d+)\s*\|.*?"
    r"pg=([+-]?\d+\.\d+)\s+vf=(\d+\.\d+)\s+kl=(\d+\.\d+)\s*\|\s*"
    r"entT=(\d+\.\d+)\s+entC=(\d+\.\d+)\s+entF=(\d+\.\d+)"
)


def parse_final_train_metrics(log_path: Path) -> Dict[str, Optional[float]]:
    out: Dict[str, Optional[float]] = {
        "final_upd": None,
        "final_pg": None,
        "final_vf": None,
        "final_kl": None,
        "final_entT": None,
        "final_entC": None,
        "final_entF": None,
    }
    if not log_path.exists():
        return out
    last_m = None
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = _UPD_LINE_RE.search(line)
        if m:
            last_m = m
    if last_m is not None:
        out["final_upd"] = float(int(last_m.group(1)))
        out["final_pg"] = float(last_m.group(2))
        out["final_vf"] = float(last_m.group(3))
        out["final_kl"] = float(last_m.group(4))
        out["final_entT"] = float(last_m.group(5))
        out["final_entC"] = float(last_m.group(6))
        out["final_entF"] = float(last_m.group(7))
    return out


def step2_matrix(games: int, eval_seed: int, force: bool = False) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    total_runs = len(CELL_SPECS) * len(SEEDS)
    idx = 0
    for arch, vf_loss, sim2real in CELL_SPECS:
        s2r_tag = "s2rT" if sim2real else "s2rF"
        bc_ckpt = CKPT_ROOT / f"bc_{s2r_tag}.pt"
        if not bc_ckpt.exists():
            raise FileNotFoundError(f"Missing BC init checkpoint: {bc_ckpt}")

        for seed in SEEDS:
            idx += 1
            rid = run_id_for(arch, vf_loss, sim2real, seed)
            save_dir = CKPT_ROOT / rid
            ckpt_path = save_dir / "spatial_latest.pt"
            log_path = LOG_ROOT / f"{rid}.log"
            eval_json = LOG_ROOT / f"eval_{rid}.json"
            eval_md = LOG_ROOT / f"eval_{rid}.md"

            if force or not _ckpt_is_complete(ckpt_path, expected_update=TARGET_UPDATES):
                if log_path.exists():
                    log_path.unlink()
                cmd = [
                    PYTHON_EXE,
                    "rl/train_spatial.py",
                    "--init-ckpt", str(bc_ckpt.relative_to(REPO_ROOT)),
                    "--save-dir", str(save_dir.relative_to(REPO_ROOT)),
                    "--run-name", f"gate1_{rid}",
                    "--critic-arch", arch,
                    "--vf-loss", vf_loss,
                    "--mode", "5",
                    "--gamma", "1.0",
                    "--gae-lambda", "0.95",
                    "--shaping", "0.0",
                    "--no-async-ppo",
                    "--ppo-epochs", "2",
                    "--target-kl", "0.02",
                    "--lr", "2e-4",
                    "--lr-end", "5e-5",
                    "--lr-schedule", "cosine",
                    "--ent-coef", "0.008",
                    "--ent-coef-end", "0.002",
                    "--critic-warmup-updates", "25",
                    "--updates", str(TARGET_UPDATES),
                    "--bc-kl-coef", "0.0",
                    "--type-explore-eps", "0.0",
                    "--coarse-explore-eps", "0.0",
                    "--eval-games", "0",
                    "--save-every", str(TARGET_UPDATES),
                    "--seed", str(seed),
                    "--log-file", str(log_path.relative_to(REPO_ROOT)),
                ]
                if sim2real:
                    cmd.append("--sim2real")
                _run_cmd(cmd, f"[{idx:2d}/{total_runs}] Train {rid}")
            else:
                print(f"[SKIP] [{idx:2d}/{total_runs}] Checkpoint already complete: {ckpt_path}", flush=True)

            if force or not _eval_json_is_valid(eval_json, expected_games=games):
                eval_cmd = [
                    PYTHON_EXE,
                    "scripts/eval_spatial_scoreboard.py",
                    "--ckpt", str(ckpt_path.relative_to(REPO_ROOT)),
                    "--games", str(games),
                    "--bots", DFA4_BOTS,
                    "--seed", str(eval_seed),
                    "--out-json", str(eval_json.relative_to(REPO_ROOT)),
                    "--out-md", str(eval_md.relative_to(REPO_ROOT)),
                ]
                if sim2real:
                    eval_cmd.append("--sim2real")
                _run_cmd(eval_cmd, f"[{idx:2d}/{total_runs}] Eval {rid} (n={games})")
            else:
                print(f"[SKIP] [{idx:2d}/{total_runs}] Eval already complete: {eval_json}", flush=True)

            ev = json.loads(eval_json.read_text(encoding="utf-8"))
            entry = ev["checkpoints"][0]
            bots = entry["bots"]
            agg = entry["aggregate"]
            tr = parse_final_train_metrics(log_path)

            records.append({
                "run_id": rid,
                "critic_arch": arch,
                "vf_loss": vf_loss,
                "sim2real": sim2real,
                "s2r_tag": s2r_tag,
                "seed": seed,
                "ckpt_path": str(ckpt_path.relative_to(REPO_ROOT)),
                "log_path": str(log_path.relative_to(REPO_ROOT)),
                "eval_json": str(eval_json.relative_to(REPO_ROOT)),
                "profarm_wr": float(bots["ProFarm"]["wr_pct"]),
                "profarm_ci": [float(bots["ProFarm"]["ci_lo_pct"]), float(bots["ProFarm"]["ci_hi_pct"])],
                "gm_wr": float(bots["Grandmaster"]["wr_pct"]),
                "greedy_wr": float(bots["GreedyBot"]["wr_pct"]),
                "fao_wr": float(bots["FarmAllOut"]["wr_pct"]),
                "dfa4_pooled_wr": float(agg["pooled_wr_pct"]),
                "dfa4_ci": [float(agg["pooled_ci_lo_pct"]), float(agg["pooled_ci_hi_pct"])],
                "farm_pct": float(agg["macro_pct_games_with_farm"]),
                "max_farms": float(agg["macro_avg_max_farms"]),
                "profarm_farm_pct": float(bots["ProFarm"]["pct_games_with_farm"]),
                "profarm_max_farms": float(bots["ProFarm"]["avg_max_farms"]),
                "avg_round": float(agg["macro_avg_round"]),
                "r18_pct": float(agg["macro_r18_pct"]),
                "r25_pct": float(agg["macro_r25_pct"]),
                "final_vf": tr["final_vf"],
                "final_kl": tr["final_kl"],
                "final_entT": tr["final_entT"],
                "final_entC": tr["final_entC"],
                "final_entF": tr["final_entF"],
            })
            # Incremental summary snapshot after every run so partial progress is inspectable
            build_and_save_summary(records, None, sim_ver_cache[0], sim_ver_cache[1], games)
    return records


def _mean_std(vals: List[float]) -> Tuple[float, float]:
    clean = [v for v in vals if v is not None and not math.isnan(v)]
    if not clean:
        return 0.0, 0.0
    arr = np.asarray(clean, dtype=np.float64)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if len(clean) >= 2 else 0.0
    return mean, std


def _fmt_ms(mean: float, std: float, dec: int = 1, pct: bool = False) -> str:
    suf = "%" if pct else ""
    return f"{mean:.{dec}f}{suf} ± {std:.{dec}f}{suf}"


def build_and_save_summary(
    records: List[Dict[str, Any]],
    bc_results: Optional[Dict[str, Dict[str, Any]]],
    sim_ver: str,
    sim_hash: str,
    games: int,
) -> Dict[str, Any]:
    # Group by cell in canonical display order
    cell_summaries: List[Dict[str, Any]] = []
    rec_by_cell: Dict[Tuple[str, str, bool], List[Dict[str, Any]]] = {}
    for r in records:
        key = (r["critic_arch"], r["vf_loss"], r["sim2real"])
        rec_by_cell.setdefault(key, []).append(r)

    metrics_keys = [
        "profarm_wr", "dfa4_pooled_wr", "gm_wr", "greedy_wr", "fao_wr",
        "farm_pct", "max_farms", "avg_round", "r18_pct", "r25_pct",
        "final_entT", "final_entC", "final_entF", "final_vf",
    ]

    for arch, vf_loss, sim2real in DISPLAY_CELL_ORDER:
        rs = sorted(rec_by_cell.get((arch, vf_loss, sim2real), []), key=lambda x: x["seed"])
        if not rs:
            continue
        s2r_tag = "s2rT" if sim2real else "s2rF"
        stats: Dict[str, Dict[str, float]] = {}
        for k in metrics_keys:
            m, s = _mean_std([r[k] for r in rs if r[k] is not None])
            stats[k] = {"mean": round(m, 3), "std": round(s, 3)}
        n_ge90_pf = sum(1 for r in rs if r["profarm_wr"] >= 90.0)
        n_ge50_dfa4 = sum(1 for r in rs if r["dfa4_pooled_wr"] >= 50.0)
        cell_summaries.append({
            "cell_id": f"{arch}_{vf_loss}_{s2r_tag}",
            "critic_arch": arch,
            "vf_loss": vf_loss,
            "sim2real": sim2real,
            "s2r_tag": s2r_tag,
            "n_seeds": len(rs),
            "seeds": [r["seed"] for r in rs],
            "n_profarm_ge_90": n_ge90_pf,
            "n_dfa4_ge_50": n_ge50_dfa4,
            "stats": stats,
        })

    cell_map = {(c["critic_arch"], c["vf_loss"], c["sim2real"]): c for c in cell_summaries}

    # Gate 1 pass bar check
    target_rs = sorted(rec_by_cell.get(("separate_gru", "bce", True), []), key=lambda x: x["seed"])
    target_cell = cell_map.get(("separate_gru", "bce", True))
    if len(target_rs) == 3 and target_cell is not None:
        pf_3of3 = all(r["profarm_wr"] >= 90.0 for r in target_rs)
        dfa4_mean = target_cell["stats"]["dfa4_pooled_wr"]["mean"]
        dfa4_ge50_mean = dfa4_mean >= 50.0
        dfa4_3of3 = all(r["dfa4_pooled_wr"] >= 50.0 for r in target_rs)
        gate1_pass = bool(pf_3of3 and dfa4_ge50_mean)
        pass_bar = {
            "status": "PASS" if gate1_pass else "FAIL",
            "profarm_ge_90_all_3_seeds": pf_3of3,
            "profarm_seed_wrs": [r["profarm_wr"] for r in target_rs],
            "dfa4_mean_wr": dfa4_mean,
            "dfa4_mean_ge_50": dfa4_ge50_mean,
            "dfa4_ge_50_all_3_seeds": dfa4_3of3,
            "dfa4_seed_wrs": [r["dfa4_pooled_wr"] for r in target_rs],
        }
    else:
        pass_bar = {"status": "INCOMPLETE", "n_target_seeds": len(target_rs)}

    # Factorial decomposition (when all 8 cells exist)
    decomp: Dict[str, Any] = {}
    if len(cell_map) == 8:
        for s2r in (False, True):
            tag = "s2rT" if s2r else "s2rF"
            dm = cell_map[("detached_linear", "mse", s2r)]["stats"]
            db = cell_map[("detached_linear", "bce", s2r)]["stats"]
            sm = cell_map[("separate_gru", "mse", s2r)]["stats"]
            sb = cell_map[("separate_gru", "bce", s2r)]["stats"]
            decomp[tag] = {
                "baseline_detlin_mse_pf": dm["profarm_wr"]["mean"],
                "bce_alone_delta_pf": round(db["profarm_wr"]["mean"] - dm["profarm_wr"]["mean"], 2),
                "sepgru_alone_delta_pf": round(sm["profarm_wr"]["mean"] - dm["profarm_wr"]["mean"], 2),
                "combined_delta_pf": round(sb["profarm_wr"]["mean"] - dm["profarm_wr"]["mean"], 2),
                "synergy_interaction_pf": round(
                    sb["profarm_wr"]["mean"] - sm["profarm_wr"]["mean"] - db["profarm_wr"]["mean"] + dm["profarm_wr"]["mean"],
                    2,
                ),
                "baseline_detlin_mse_dfa4": dm["dfa4_pooled_wr"]["mean"],
                "bce_alone_delta_dfa4": round(db["dfa4_pooled_wr"]["mean"] - dm["dfa4_pooled_wr"]["mean"], 2),
                "sepgru_alone_delta_dfa4": round(sm["dfa4_pooled_wr"]["mean"] - dm["dfa4_pooled_wr"]["mean"], 2),
                "combined_delta_dfa4": round(sb["dfa4_pooled_wr"]["mean"] - dm["dfa4_pooled_wr"]["mean"], 2),
                "synergy_interaction_dfa4": round(
                    sb["dfa4_pooled_wr"]["mean"] - sm["dfa4_pooled_wr"]["mean"] - db["dfa4_pooled_wr"]["mean"] + dm["dfa4_pooled_wr"]["mean"],
                    2,
                ),
            }
        sb_f = cell_map[("separate_gru", "bce", False)]["stats"]
        sb_t = cell_map[("separate_gru", "bce", True)]["stats"]
        decomp["sim2real_gap_sepgru_bce"] = {
            "pf_delta_T_minus_F": round(sb_t["profarm_wr"]["mean"] - sb_f["profarm_wr"]["mean"], 2),
            "dfa4_delta_T_minus_F": round(sb_t["dfa4_pooled_wr"]["mean"] - sb_f["dfa4_pooled_wr"]["mean"], 2),
            "gm_delta_T_minus_F": round(sb_t["gm_wr"]["mean"] - sb_f["gm_wr"]["mean"], 2),
            "greedy_delta_T_minus_F": round(sb_t["greedy_wr"]["mean"] - sb_f["greedy_wr"]["mean"], 2),
            "fao_delta_T_minus_F": round(sb_t["fao_wr"]["mean"] - sb_f["fao_wr"]["mean"], 2),
        }

    # Summarize BC baselines if present on disk
    bc_summary: Dict[str, Any] = {}
    for s2r_tag in ("s2rF", "s2rT"):
        if bc_results and s2r_tag in bc_results:
            ev = bc_results[s2r_tag]
        else:
            p = LOG_ROOT / f"eval_bc_{s2r_tag}.json"
            ev = json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
        if ev and ev.get("checkpoints"):
            ent = ev["checkpoints"][0]
            bots = ent["bots"]
            agg = ent["aggregate"]
            bc_summary[s2r_tag] = {
                "profarm_wr": float(bots["ProFarm"]["wr_pct"]),
                "dfa4_pooled_wr": float(agg["pooled_wr_pct"]),
                "gm_wr": float(bots["Grandmaster"]["wr_pct"]),
                "greedy_wr": float(bots["GreedyBot"]["wr_pct"]),
                "fao_wr": float(bots["FarmAllOut"]["wr_pct"]),
                "farm_pct": float(agg["macro_pct_games_with_farm"]),
                "max_farms": float(agg["macro_avg_max_farms"]),
                "avg_round": float(agg["macro_avg_round"]),
                "r18_pct": float(agg["macro_r18_pct"]),
                "r25_pct": float(agg["macro_r25_pct"]),
            }

    summary = {
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sim_physics_version": sim_ver,
        "sim_hash": sim_hash,
        "eval_games_per_bot": games,
        "completed_runs": len(records),
        "total_runs": len(CELL_SPECS) * len(SEEDS),
        "bc_baselines": bc_summary,
        "gate1_pass_bar": pass_bar,
        "decomposition": decomp,
        "cells": cell_summaries,
        "runs": sorted(
            records,
            key=lambda r: (
                DISPLAY_CELL_ORDER.index((r["critic_arch"], r["vf_loss"], r["sim2real"])),
                r["seed"],
            ),
        ),
    }

    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    json_path = LOG_ROOT / "gate1_summary.json"
    md_path = LOG_ROOT / "gate1_summary.md"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    md_path.write_text(_render_summary_md(summary), encoding="utf-8")
    return summary


def _render_summary_md(s: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Gate 1 — Unbundled 2x2x2 x 3-Seed Critic Matrix (`lambda=0.95`)")
    lines.append("")
    lines.append(f"- **Timestamp (UTC):** `{s['timestamp_utc']}` | **Progress:** `{s['completed_runs']}/{s['total_runs']}` runs")
    lines.append(f"- **Sim Provenance:** `{s['sim_physics_version']}` | `sim_hash={s['sim_hash']}`")
    lines.append(f"- **Evaluation:** `scripts/eval_spatial_scoreboard.py --games {s['eval_games_per_bot']} --bots {DFA4_BOTS}`")
    lines.append("")

    pb = s["gate1_pass_bar"]
    lines.append(f"## Gate 1 Pass Bar: **{pb['status']}**")
    if pb["status"] in ("PASS", "FAIL"):
        lines.append(
            f"- `separate_gru / bce / sim2real=T` vs ProFarm `>=90%` in 3/3 seeds: "
            f"**{'PASS' if pb['profarm_ge_90_all_3_seeds'] else 'FAIL'}** "
            f"(`{', '.join(f'{w:.1f}%' for w in pb['profarm_seed_wrs'])}`)"
        )
        lines.append(
            f"- `separate_gru / bce / sim2real=T` DFA-4 pooled WR `>=50%`: "
            f"**{'PASS' if pb['dfa4_mean_ge_50'] else 'FAIL'}** "
            f"(3-seed mean `{pb['dfa4_mean_wr']:.1f}%`; per-seed `{', '.join(f'{w:.1f}%' for w in pb['dfa4_seed_wrs'])}`)"
        )
    lines.append("")

    bc = s.get("bc_baselines", {})
    if bc:
        lines.append("## Step 1: Fresh `v2026.3` BC Baselines (`n=400`/bot)")
        lines.append("")
        lines.append("| Baseline | ProFarm WR | DFA-4 Pooled | GM WR | Greedy WR | FAO WR | Farm% | MaxFarms | Avg R | R18+% | R25+% |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for tag in ("s2rF", "s2rT"):
            if tag not in bc:
                continue
            b = bc[tag]
            lines.append(
                f"| `bc_{tag}.pt` | **{b['profarm_wr']:.1f}%** | **{b['dfa4_pooled_wr']:.1f}%** | "
                f"{b['gm_wr']:.1f}% | {b['greedy_wr']:.1f}% | {b['fao_wr']:.1f}% | "
                f"{b['farm_pct']:.1f}% | {b['max_farms']:.2f} | {b['avg_round']:.1f} | "
                f"{b['r18_pct']:.1f}% | {b['r25_pct']:.1f}% |"
            )
        lines.append("")

    lines.append("## Step 2A: 3-Seed Cell Summary (Mean ± Std across seeds 101, 202, 303)")
    lines.append("")
    lines.append(
        "| Cell (`arch / vf / s2r`) | ProFarm WR | DFA-4 Pooled | GM WR | Greedy WR | FAO WR | "
        "Farm% | MaxFarms | Avg R | R18+% | R25+% | Final `entC` | Final `entF` |"
    )
    lines.append(
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    )
    for c in s["cells"]:
        st = c["stats"]
        label = f"`{c['critic_arch']} / {c['vf_loss']} / {c['s2r_tag']}`"
        lines.append(
            f"| {label} | "
            f"**{_fmt_ms(st['profarm_wr']['mean'], st['profarm_wr']['std'], 1, True)}** | "
            f"**{_fmt_ms(st['dfa4_pooled_wr']['mean'], st['dfa4_pooled_wr']['std'], 1, True)}** | "
            f"{_fmt_ms(st['gm_wr']['mean'], st['gm_wr']['std'], 1, True)} | "
            f"{_fmt_ms(st['greedy_wr']['mean'], st['greedy_wr']['std'], 1, True)} | "
            f"{_fmt_ms(st['fao_wr']['mean'], st['fao_wr']['std'], 1, True)} | "
            f"{_fmt_ms(st['farm_pct']['mean'], st['farm_pct']['std'], 1, True)} | "
            f"{_fmt_ms(st['max_farms']['mean'], st['max_farms']['std'], 2)} | "
            f"{_fmt_ms(st['avg_round']['mean'], st['avg_round']['std'], 1)} | "
            f"{_fmt_ms(st['r18_pct']['mean'], st['r18_pct']['std'], 1, True)} | "
            f"{_fmt_ms(st['r25_pct']['mean'], st['r25_pct']['std'], 1, True)} | "
            f"{_fmt_ms(st['final_entC']['mean'], st['final_entC']['std'], 2)} | "
            f"{_fmt_ms(st['final_entF']['mean'], st['final_entF']['std'], 2)} |"
        )
    lines.append("")

    decomp = s.get("decomposition", {})
    if decomp:
        lines.append("## Step 2B: Factorial Decomposition (Mean WR Effects)")
        lines.append("")
        lines.append("| Regime | Baseline (`detlin/mse`) | `+bce` alone | `+sepgru` alone | `sepgru+bce` total | Interaction (Synergy) |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
        for tag in ("s2rF", "s2rT"):
            d = decomp[tag]
            lines.append(
                f"| `{tag}` ProFarm WR | {d['baseline_detlin_mse_pf']:.1f}% | "
                f"{d['bce_alone_delta_pf']:+.1f}pp | {d['sepgru_alone_delta_pf']:+.1f}pp | "
                f"{d['combined_delta_pf']:+.1f}pp | **{d['synergy_interaction_pf']:+.1f}pp** |"
            )
            lines.append(
                f"| `{tag}` DFA-4 Pooled WR | {d['baseline_detlin_mse_dfa4']:.1f}% | "
                f"{d['bce_alone_delta_dfa4']:+.1f}pp | {d['sepgru_alone_delta_dfa4']:+.1f}pp | "
                f"{d['combined_delta_dfa4']:+.1f}pp | **{d['synergy_interaction_dfa4']:+.1f}pp** |"
            )
        g = decomp["sim2real_gap_sepgru_bce"]
        lines.append("")
        lines.append(
            f"- **`sim2real=T` vs `sim2real=F` gap (`separate_gru / bce`):** "
            f"ProFarm `{g['pf_delta_T_minus_F']:+.1f}pp`, DFA-4 `{g['dfa4_delta_T_minus_F']:+.1f}pp`, "
            f"GM `{g['gm_delta_T_minus_F']:+.1f}pp`, Greedy `{g['greedy_delta_T_minus_F']:+.1f}pp`, "
            f"FAO `{g['fao_delta_T_minus_F']:+.1f}pp`."
        )
        lines.append("")

    lines.append("## Step 2C: Per-Seed Results (All 24 Runs)")
    lines.append("")
    lines.append(
        "| Run ID | ProFarm WR | DFA-4 Pooled | GM WR | Greedy WR | FAO WR | "
        "Farm% | MaxFarms | Avg R | R18+% | R25+% | `entC` | `entF` | `vf` |"
    )
    lines.append(
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    )
    for r in s["runs"]:
        ec = f"{r['final_entC']:.2f}" if r["final_entC"] is not None else "-"
        ef = f"{r['final_entF']:.2f}" if r["final_entF"] is not None else "-"
        vf = f"{r['final_vf']:.3f}" if r["final_vf"] is not None else "-"
        lines.append(
            f"| `{r['run_id']}` | **{r['profarm_wr']:.1f}%** | **{r['dfa4_pooled_wr']:.1f}%** | "
            f"{r['gm_wr']:.1f}% | {r['greedy_wr']:.1f}% | {r['fao_wr']:.1f}% | "
            f"{r['farm_pct']:.1f}% | {r['max_farms']:.2f} | {r['avg_round']:.1f} | "
            f"{r['r18_pct']:.1f}% | {r['r25_pct']:.1f}% | {ec} | {ef} | {vf} |"
        )
    lines.append("")
    return "\n".join(lines)


def step3_h2h_rushers(records: List[Dict[str, Any]], games: int, eval_seed: int, force: bool = False) -> Dict[str, Any]:
    def _pick_best(sim2real_flag: bool) -> Dict[str, Any]:
        cands = [
            r for r in records
            if r["critic_arch"] == "separate_gru"
            and r["vf_loss"] == "bce"
            and r["sim2real"] == sim2real_flag
        ]
        if not cands:
            raise RuntimeError(f"No separate_gru/bce/sim2real={sim2real_flag} runs found for H2H!")
        return max(cands, key=lambda r: (r["dfa4_pooled_wr"], r["profarm_wr"]))

    best_t = _pick_best(True)
    best_f = _pick_best(False)
    out_json = LOG_ROOT / "gate1_h2h_rushers.json"
    out_md = LOG_ROOT / "gate1_h2h_rushers.md"

    ckpts = [
        best_t["ckpt_path"],
        best_f["ckpt_path"],
        str(HISTORICAL_RUSHERS[0].relative_to(REPO_ROOT)),
        str(HISTORICAL_RUSHERS[1].relative_to(REPO_ROOT)),
    ]
    print(f"\n[STEP 3] Best sepgru/bce/s2rT: {best_t['run_id']} (DFA-4={best_t['dfa4_pooled_wr']:.1f}%, ProFarm={best_t['profarm_wr']:.1f}%)", flush=True)
    print(f"[STEP 3] Best sepgru/bce/s2rF: {best_f['run_id']} (DFA-4={best_f['dfa4_pooled_wr']:.1f}%, ProFarm={best_f['profarm_wr']:.1f}%)", flush=True)

    need_run = force or (not out_json.exists())
    if not need_run:
        try:
            old = json.loads(out_json.read_text(encoding="utf-8"))
            old_paths = [Path(c["meta"]["path"]).as_posix() for c in old.get("checkpoints", [])]
            want_paths = [Path(p).as_posix() for p in ckpts]
            if old_paths != want_paths or old.get("h2h", {}).get("games_per_pair") != games:
                need_run = True
        except Exception:
            need_run = True

    if need_run:
        cmd = [
            PYTHON_EXE,
            "scripts/eval_spatial_scoreboard.py",
            "--ckpts", *ckpts,
            "--games", str(games),
            "--h2h",
            "--bots", DFA4_BOTS,
            "--per-ckpt-sim2real",
            "--allow-hash-mismatch",
            "--seed", str(eval_seed),
            "--out-json", str(out_json.relative_to(REPO_ROOT)),
            "--out-md", str(out_md.relative_to(REPO_ROOT)),
        ]
        _run_cmd(cmd, f"Step 3 H2H vs Historical Frozen Rushers (n={games})")
    else:
        print(f"[SKIP] Step 3 H2H already complete: {out_json}", flush=True)

    return json.loads(out_json.read_text(encoding="utf-8"))


sim_ver_cache: Tuple[str, str] = ("", "")


def main() -> int:
    global sim_ver_cache
    ap = argparse.ArgumentParser(description="Gate 1 Unbundled 2x2x2 x 3-Seed Orchestrator")
    ap.add_argument("--games", type=int, default=400, help="Scoreboard & H2H games per bot/pair (default: 400)")
    ap.add_argument("--eval-seed", type=int, default=0, help="Deterministic seed for eval_spatial_scoreboard.py")
    ap.add_argument("--force", action="store_true", help="Force re-run even if checkpoints/evals exist")
    ap.add_argument("--skip-h2h", action="store_true", help="Skip Step 3 H2H check")
    args = ap.parse_args()

    CKPT_ROOT.mkdir(parents=True, exist_ok=True)
    LOG_ROOT.mkdir(parents=True, exist_ok=True)

    sim_ver, sim_h = verify_frozen_sim()
    sim_ver_cache = (sim_ver, sim_h)
    print(f"[GATE 1] Verified frozen sim: {sim_ver} | sim_hash={sim_h}", flush=True)

    t0 = time.perf_counter()
    bc_results = step1_bc_baselines(games=args.games, eval_seed=args.eval_seed, force=args.force)
    records = step2_matrix(games=args.games, eval_seed=args.eval_seed, force=args.force)
    summary = build_and_save_summary(records, bc_results, sim_ver, sim_h, args.games)

    if not args.skip_h2h:
        step3_h2h_rushers(records, games=args.games, eval_seed=args.eval_seed, force=args.force)

    el = time.perf_counter() - t0
    print(f"\n[GATE 1 COMPLETE] Total elapsed: {el/60.0:.1f} min | Pass Bar: {summary['gate1_pass_bar']['status']}", flush=True)
    print(f"  Summary MD:   {LOG_ROOT / 'gate1_summary.md'}", flush=True)
    print(f"  Summary JSON: {LOG_ROOT / 'gate1_summary.json'}", flush=True)
    if not args.skip_h2h:
        print(f"  H2H MD:       {LOG_ROOT / 'gate1_h2h_rushers.md'}", flush=True)
        print(f"  H2H JSON:     {LOG_ROOT / 'gate1_h2h_rushers.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
