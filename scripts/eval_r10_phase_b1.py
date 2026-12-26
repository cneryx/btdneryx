"""
Phase B1 Evaluator — 3-Policy Gen 4 QRE Mix Exploitability (`scripts/eval_r10_phase_b1.py`).

Evaluates both fresh 650-update (85.2M-transition) QRE exploiters (`exp_qre_self`, `exp_qre_cross`)
via `scripts/eval_v5_scoreboard.py --skip-bots --h2h --games 400 --sim2real --allow-hash-mismatch --map-path data/maps/offside.toml`
against each of the 3 mixture members (`exp_g4_self`, `v5_psro_g4_s1`, `v5_psro_g4_s2`),
runs `check_exploiter_hygiene` on both `train_metrics.jsonl` logs, computes exact weighted
mixture WR (`0.40 * WR_exp_g4_self + 0.35 * WR_g4_s1 + 0.25 * WR_g4_s2`) + 95% CI,
worst-member WR, `upd_to_90%`, `tail5_mean_wr_pct`, and saves:
  `logs/r10_probes/phase_b1_qre_exploitability.json`.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl.nash_psro import check_exploiter_hygiene, evaluate_exploiter_vs_nash_mixture


QRE_WEIGHTS: Dict[str, float] = {
    "exp_g4_self": 0.40,
    "v5_psro_g4_s1": 0.35,
    "v5_psro_g4_s2": 0.25,
}

MEMBER_CKPTS: Dict[str, Path] = {
    "exp_g4_self": REPO_ROOT / "checkpoints_r10_probes/qre_mix_league/exp_g4_self.pt",
    "v5_psro_g4_s1": REPO_ROOT / "checkpoints_r10_probes/qre_mix_league/v5_psro_g4_s1.pt",
    "v5_psro_g4_s2": REPO_ROOT / "checkpoints_r10_probes/qre_mix_league/v5_psro_g4_s2.pt",
}

GATE_CEILING_PCT = 68.0
STRETCH_CEILING_PCT = 65.0


def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _mixture_bootstrap_ci(
    per_member_cells: Dict[str, Dict[str, Any]],
    weights: Dict[str, float],
    n_boot: int = 5000,
    seed: int = 20261011,
) -> Dict[str, float]:
    """
    Seat-stratified multinomial bootstrap 95% CI over weighted mixture WR:
      M = sum_i w_i * (0.5 * p_{i,P0} + 0.5 * p_{i,P1})
    plus analytical Wald SE cross-check.
    """
    rng = np.random.default_rng(int(seed))
    boot_mix = np.zeros((int(n_boot),), dtype=np.float64)
    point_mix = 0.0
    var_wald = 0.0

    for nm, w in weights.items():
        cell = per_member_cells[nm]
        n_ab = int(cell.get("ab_completed", 0))
        n_ba = int(cell.get("ba_completed", 0))
        if n_ab > 0 and n_ba > 0 and "ab_p0_eff_wins" in cell and "ba_p0_eff_wins" in cell:
            p0 = max(0.0, min(1.0, float(cell["ab_p0_eff_wins"]) / float(n_ab)))
            # ba_p0_eff_wins is opponent (P0) wins; exploiter is P1 in ba half
            p1 = max(0.0, min(1.0, 1.0 - float(cell["ba_p0_eff_wins"]) / float(n_ba)))
            b0 = rng.binomial(n_ab, p0, size=int(n_boot)).astype(np.float64) / float(n_ab)
            b1 = rng.binomial(n_ba, p1, size=int(n_boot)).astype(np.float64) / float(n_ba)
            b_m = (n_ab * b0 + n_ba * b1) / float(n_ab + n_ba)
            p_m = (n_ab * p0 + n_ba * p1) / float(n_ab + n_ba)
            var_m = ((n_ab / float(n_ab + n_ba)) ** 2) * (p0 * (1.0 - p0) / n_ab) + (
                (n_ba / float(n_ab + n_ba)) ** 2
            ) * (p1 * (1.0 - p1) / n_ba)
        else:
            comp = max(1, int(cell["completed"]))
            aw = max(0, int(cell["a_wins"]))
            dr = max(0, int(cell["draws"]))
            bw = max(0, int(cell["b_wins"]))
            probs = np.array([aw, dr, bw], dtype=np.float64) / float(comp)
            draws_b = rng.multinomial(comp, probs, size=int(n_boot))
            b_m = (draws_b[:, 0] + 0.5 * draws_b[:, 1]) / float(comp)
            p_m = (aw + 0.5 * dr) / float(comp)
            var_m = p_m * (1.0 - p_m) / float(comp)
        boot_mix += float(w) * b_m
        point_mix += float(w) * p_m
        var_wald += (float(w) ** 2) * var_m

    lo, hi = np.percentile(boot_mix, [2.5, 97.5])
    se = math.sqrt(max(var_wald, 0.0))
    return {
        "mixture_wr_pct": round(100.0 * point_mix, 3),
        "boot_ci95_lo_pct": round(100.0 * float(lo), 3),
        "boot_ci95_hi_pct": round(100.0 * float(hi), 3),
        "wald_se_pct": round(100.0 * se, 3),
        "wald_ci95_lo_pct": round(100.0 * max(0.0, point_mix - 1.959963984540054 * se), 3),
        "wald_ci95_hi_pct": round(100.0 * min(1.0, point_mix + 1.959963984540054 * se), 3),
        "n_boot": int(n_boot),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase B1 QRE 3-Policy Mix Exploitability Evaluator")
    ap.add_argument("--games", type=int, default=400)
    ap.add_argument("--seed", type=int, default=210001)
    ap.add_argument("--out-json", default="logs/r10_probes/phase_b1_qre_exploitability.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    py = sys.executable
    eval_dir = REPO_ROOT / "logs/r10_probes/b1_evals"
    eval_dir.mkdir(parents=True, exist_ok=True)

    exploiters = [
        (
            "exp_qre_self",
            REPO_ROOT / "checkpoints_r10_probes/exp_qre_self/latest.pt",
            REPO_ROOT / "checkpoints_r10_probes/exp_qre_self/train_metrics.jsonl",
            "checkpoints_v5_nash_psro_r8/exp_g4_self/latest.pt",
        ),
        (
            "exp_qre_cross",
            REPO_ROOT / "checkpoints_r10_probes/exp_qre_cross/latest.pt",
            REPO_ROOT / "checkpoints_r10_probes/exp_qre_cross/train_metrics.jsonl",
            "checkpoints_v5_nash_psro_r8/v5_randlock_anchor/latest.pt",
        ),
    ]

    results: Dict[str, Any] = {}
    max_mix_wr = 0.0
    worst_exp_name = ""

    for e_idx, (exp_name, exp_ckpt, jsonl_path, init_src) in enumerate(exploiters):
        assert exp_ckpt.exists(), f"Missing exploiter checkpoint: {exp_ckpt}"
        per_member_scores: Dict[str, float] = {}
        per_member_cells: Dict[str, Dict[str, Any]] = {}

        for m_idx, (mem_name, mem_ckpt) in enumerate(MEMBER_CKPTS.items()):
            out_j = eval_dir / f"{exp_name}_vs_{mem_name}.json"
            out_m = eval_dir / f"{exp_name}_vs_{mem_name}.md"
            cmd = [
                py,
                "scripts/eval_v5_scoreboard.py",
                "--ckpts",
                str(exp_ckpt),
                str(mem_ckpt),
                "--skip-bots",
                "--h2h",
                "--games",
                str(int(args.games)),
                "--sim2real",
                "--allow-hash-mismatch",
                "--data-dir",
                "data",
                "--map-path",
                "data/maps/offside.toml",
                "--seed",
                str(int(args.seed) + e_idx * 1000 + m_idx * 17),
                "--out-json",
                str(out_j),
                "--out-md",
                str(out_m),
            ]
            print(f"[{_utc_now()}][PhaseB1-Eval] Running {exp_name} vs {mem_name} ({args.games}g)...", flush=True)
            subprocess.run(cmd, check=True, cwd=str(REPO_ROOT))
            data = json.loads(out_j.read_text(encoding="utf-8"))
            pairs = (data.get("h2h") or {}).get("pairs") or []
            assert pairs, f"No H2H pair in {out_j}"
            cell = pairs[0]
            per_member_cells[mem_name] = cell
            per_member_scores[mem_name] = float(cell["wr_pct"]) / 100.0

        hygiene = check_exploiter_hygiene(jsonl_path)
        mix_eval = evaluate_exploiter_vs_nash_mixture(
            per_member_scores,
            QRE_WEIGHTS,
            gate_threshold=GATE_CEILING_PCT / 100.0,
            stretch_threshold=STRETCH_CEILING_PCT / 100.0,
        )
        ci_block = _mixture_bootstrap_ci(per_member_cells, QRE_WEIGHTS, n_boot=5000, seed=int(args.seed) + e_idx * 97)
        mix_wr_pct = ci_block["mixture_wr_pct"]
        if mix_wr_pct > max_mix_wr:
            max_mix_wr = mix_wr_pct
            worst_exp_name = exp_name

        results[exp_name] = {
            "init_ckpt": init_src,
            "ckpt_path": str(exp_ckpt),
            "train_metrics_jsonl": str(jsonl_path),
            "per_member_cells": per_member_cells,
            "mixture_eval": mix_eval,
            "mixture_ci": ci_block,
            "hygiene": hygiene,
            "passes_68_gate": bool(mix_wr_pct <= GATE_CEILING_PCT),
            "passes_65_stretch": bool(mix_wr_pct <= STRETCH_CEILING_PCT),
        }
        print(
            f"  -> {exp_name}: MixWR={mix_wr_pct:.2f}% [{ci_block['boot_ci95_lo_pct']:.2f}%, {ci_block['boot_ci95_hi_pct']:.2f}%] "
            f"| worst_member={mix_eval['worst_member']} ({mix_eval['worst_member_wr_pct']:.2f}%) "
            f"| upd_to_90%={hygiene['upd_to_90_pct']} | tail5_wr={hygiene['tail5_mean_wr_pct']:.2f}% | healthy={hygiene['healthy']}",
            flush=True,
        )

    passes_gate = bool(max_mix_wr <= GATE_CEILING_PCT)
    passes_stretch = bool(max_mix_wr <= STRETCH_CEILING_PCT)
    verdict = "PASS_STRETCH" if passes_stretch else ("PASS" if passes_gate else "FAIL")

    payload = {
        "timestamp_utc": _utc_now(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "qre_weights": QRE_WEIGHTS,
        "games_per_member": int(args.games),
        "gate_ceiling_pct": GATE_CEILING_PCT,
        "stretch_ceiling_pct": STRETCH_CEILING_PCT,
        "worst_exploiter": worst_exp_name,
        "max_mixture_wr_pct": round(max_mix_wr, 3),
        "passes_68_gate": passes_gate,
        "passes_65_stretch": passes_stretch,
        "verdict": verdict,
        "exploiters": results,
    }

    out_p = REPO_ROOT / args.out_json
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[{_utc_now()}][PhaseB1-Eval] Saved -> {out_p} | MaxMixWR={max_mix_wr:.2f}% | Verdict={verdict}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
