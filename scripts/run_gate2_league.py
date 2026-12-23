"""
Gate 2 — Farm-vs-Rush League Runner on Fast v4 (separate_gru / bce / sim2real=T, lambda=0.95).

Seeds each run's league directory with frozen historical rushers (`frozen_v2_c16.pt` and
`frozen_v3_latest.pt`), trains via `rl/train_spatial.py` with online whole-episode 2-slot PFSP
(no frozen payoff_json, no FIFO-6 deletion, zero logit hacks, zero reward shaping), and optionally
runs a full N=400 10-bot + mirror-balanced H2H evaluation via `scripts/eval_spatial_scoreboard.py`.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON_EXE = sys.executable

DEFAULT_INIT_CKPT = REPO_ROOT / "checkpoints_gate1" / "bc_s2rT.pt"
FROZEN_V2_C16 = REPO_ROOT / "checkpoints_spatial_offside_v2" / "spatial_offside_v2_c16.pt"
FROZEN_V3_LATEST = REPO_ROOT / "checkpoints_spatial_offside_v3" / "spatial_latest.pt"


def seed_league_dir(league_dir: Path, fresh: bool = True) -> None:
    if fresh and league_dir.exists():
        shutil.rmtree(league_dir)
    league_dir.mkdir(parents=True, exist_ok=True)
    for src, dst_name in [
        (FROZEN_V2_C16, "frozen_v2_c16.pt"),
        (FROZEN_V3_LATEST, "frozen_v3_latest.pt"),
    ]:
        if not src.exists():
            raise FileNotFoundError(f"Missing frozen rusher checkpoint: {src}")
        dst = league_dir / dst_name
        if not dst.exists():
            shutil.copy2(src, dst)


def run_cmd(cmd: List[str]) -> None:
    print(f"[RUN] {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT))
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {proc.returncode}: {' '.join(cmd)}")


def print_gate2_check(eval_json_path: Path, seed_label: str) -> None:
    if not eval_json_path.exists():
        return
    data = json.loads(eval_json_path.read_text(encoding="utf-8"))
    ckpts = data.get("checkpoints", [])
    if not ckpts:
        return
    rep = ckpts[0]
    bots = rep.get("bots", {})
    agg = rep.get("aggregate", {})
    dfa4 = ["ProFarm", "Grandmaster", "GreedyBot", "FarmAllOut"]
    print(f"\n=== GATE 2 SELF-CHECK: {seed_label} ===", flush=True)
    for b in dfa4:
        if b in bots:
            r = bots[b]
            print(
                f"  DFA-4 {b:12s}: {r['wr_pct']:5.1f}% [{r['ci_lo_pct']:4.1f}%, {r['ci_hi_pct']:4.1f}%] "
                f"| AvgR={r['avg_round']:.1f} R18+={r['r18_pct']:.1f}% R25+={r['r25_pct']:.1f}% "
                f"| Farm%={r['pct_games_with_farm']:.1f}% MaxFarms={r['avg_max_farms']:.2f}",
                flush=True,
            )
    if agg:
        print(
            f"  10-Bot Pooled     : {agg['pooled_wr_pct']:5.1f}% [{agg['pooled_ci_lo_pct']:4.1f}%, {agg['pooled_ci_hi_pct']:4.1f}%] "
            f"| AvgR={agg['macro_avg_round']:.1f} R18+={agg['macro_r18_pct']:.1f}% R25+={agg['macro_r25_pct']:.1f}% "
            f"| Farm%={agg['macro_pct_games_with_farm']:.1f}% MaxFarms={agg['macro_avg_max_farms']:.2f}",
            flush=True,
        )
    h2h = data.get("h2h") or {}
    mat = h2h.get("matrix") or {}
    lbl = rep["meta"]["label"]
    if lbl in mat:
        for opp, cell in mat[lbl].items():
            print(
                f"  H2H vs {opp:22s}: {cell['wr_pct']:5.1f}% [{cell['ci_lo_pct']:4.1f}%, {cell['ci_hi_pct']:4.1f}%] "
                f"(P0={cell['a_as_p0_wr_pct']:.1f}% P1={cell['a_as_p1_wr_pct']:.1f}% AvgR={cell['avg_round']:.1f})",
                flush=True,
            )
    print("=========================================\n", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Gate 2 v4 Spatial League Runner")
    p.add_argument("--seeds", type=int, nargs="+", default=[101])
    p.add_argument("--tag", default="", help="Optional experiment tag suffix (empty = canonical gate2)")
    p.add_argument("--init-ckpt", default=str(DEFAULT_INIT_CKPT))
    p.add_argument("--mode", type=int, default=23)
    p.add_argument("--league-frac", type=float, default=0.65)
    p.add_argument("--cycle-updates", type=int, default=200)
    p.add_argument("--critic-warmup-updates", type=int, default=25)
    p.add_argument("--updates", type=int, default=1200)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--lr-end", type=float, default=4e-5)
    p.add_argument("--lr-schedule", default="cosine")
    p.add_argument("--ent-coef", type=float, default=0.005)
    p.add_argument("--ent-coef-end", type=float, default=0.0008)
    p.add_argument("--spatial-ent-coef", type=float, default=0.00015)
    p.add_argument("--spatial-ent-coef-end", type=float, default=0.00002)
    p.add_argument("--ppo-epochs", type=int, default=2)
    p.add_argument("--target-kl", type=float, default=0.02)
    p.add_argument("--bc-kl-ckpt", default="")
    p.add_argument("--bc-kl-coef", type=float, default=0.0)
    p.add_argument("--bc-kl-coef-end", type=float, default=0.0)
    p.add_argument("--no-bc-kl-reverse", action="store_true")
    p.add_argument("--eval-every", type=int, default=0)
    p.add_argument("--eval-every-games", type=int, default=64)
    p.add_argument("--eval-games", type=int, default=400)
    p.add_argument("--skip-eval", action="store_true")
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    ckpt_root = REPO_ROOT / ("checkpoints_gate2" if not args.tag else f"checkpoints_gate2_{args.tag}")
    log_root = REPO_ROOT / "logs" / "gate2_league"
    log_root.mkdir(parents=True, exist_ok=True)
    prefix = "gate2" if not args.tag else f"gate2_{args.tag}"

    for seed in args.seeds:
        save_dir = ckpt_root / f"s{seed}"
        league_dir = ckpt_root / f"s{seed}_league"
        log_file = log_root / f"{prefix}_s{seed}.log"

        seed_league_dir(league_dir, fresh=(not args.resume))
        if (not args.resume) and log_file.exists():
            log_file.unlink()

        init_ckpt = str(save_dir / "spatial_latest.pt") if args.resume else args.init_ckpt
        train_cmd = [
            PYTHON_EXE,
            "rl/train_spatial.py",
            "--init-ckpt", init_ckpt,
            "--save-dir", str(save_dir),
            "--run-name", f"{prefix}_s{seed}",
            "--critic-arch", "separate_gru",
            "--vf-loss", "bce",
            "--sim2real",
            "--mode", str(args.mode),
            "--league-dir", str(league_dir),
            "--league-allow-hash-mismatch",
            "--league-frac", str(args.league_frac),
            "--cycle-updates", str(args.cycle_updates),
            "--gamma", "1.0",
            "--gae-lambda", "0.95",
            "--shaping", "0.0",
            "--no-async-ppo",
            "--ppo-epochs", str(args.ppo_epochs),
            "--target-kl", str(args.target_kl),
            "--critic-warmup-updates", str(args.critic_warmup_updates),
            "--updates", str(args.updates),
            "--lr", str(args.lr),
            "--lr-end", str(args.lr_end),
            "--lr-schedule", str(args.lr_schedule),
            "--ent-coef", str(args.ent_coef),
            "--ent-coef-end", str(args.ent_coef_end),
            "--spatial-ent-coef", str(args.spatial_ent_coef),
            "--spatial-ent-coef-end", str(args.spatial_ent_coef_end),
            "--bc-kl-coef", str(args.bc_kl_coef),
            "--bc-kl-coef-end", str(args.bc_kl_coef_end),
            "--type-explore-eps", "0.0",
            "--coarse-explore-eps", "0.0",
            "--eval-games", "0",
            "--eval-every", str(args.eval_every),
            "--eval-every-games", str(args.eval_every_games),
            "--seed", str(seed),
            "--log-file", str(log_file),
        ]
        if args.resume:
            train_cmd.append("--resume")
        if args.bc_kl_coef > 0.0 and args.bc_kl_ckpt:
            train_cmd.extend(["--bc-kl-ckpt", args.bc_kl_ckpt])
            if args.no_bc_kl_reverse:
                train_cmd.append("--no-bc-kl-reverse")
            else:
                train_cmd.append("--bc-kl-reverse")

        run_cmd(train_cmd)

        if not args.skip_eval:
            out_json = log_root / f"{prefix}_s{seed}_eval.json"
            out_md = log_root / f"{prefix}_s{seed}_eval.md"
            eval_cmd = [
                PYTHON_EXE,
                "scripts/eval_spatial_scoreboard.py",
                "--ckpts",
                str(save_dir / "spatial_latest.pt"),
                str(FROZEN_V2_C16),
                str(FROZEN_V3_LATEST),
                "--games", str(args.eval_games),
                "--h2h",
                "--per-ckpt-sim2real",
                "--allow-hash-mismatch",
                "--seed", str(seed),
                "--out-json", str(out_json),
                "--out-md", str(out_md),
            ]
            run_cmd(eval_cmd)
            print_gate2_check(out_json, f"{prefix}_s{seed}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
