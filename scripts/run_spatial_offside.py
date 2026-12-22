"""
Multi-cycle Offside v4 Unrestricted 2px Spatial RL Lab runner.

Runs consecutive cycles of `rl/train_spatial.py`, archives every cycle checkpoint,
updates the PFSP league folder (keeping up to 6 diverse snapshots), and appends a
clean markdown summary row to `logs/spatial_offside_log.md` after every cycle.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SAVE_DIR = ROOT / "checkpoints_spatial_offside"
LEAGUE_DIR = SAVE_DIR / "league"
LOG_FILE = ROOT / "logs" / "spatial_offside_log.md"
PY = str(ROOT / ".venv" / "Scripts" / "python.exe")


def _ensure_log_header() -> None:
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    if not LOG_FILE.exists():
        LOG_FILE.write_text(
            "# Offside v4 Unrestricted 2px Spatial (`30×40 × 8×8 = 76,800` spots) Training Log\n\n"
            "| Cycle | Upds | Time | Train WR | avgR | entT | entC | entF | GM | Greedy | ProFarm | FAO | NFM | HFI | NFI | TFW | CBM | NIV |\n"
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n",
            encoding="utf-8",
        )


def _prune_league(league_dir: Path = LEAGUE_DIR, max_snaps: int = 6) -> None:
    snaps = sorted(league_dir.glob("spatial_c*.pt"), key=lambda p: p.stat().st_mtime)
    while len(snaps) > max_snaps:
        old = snaps.pop(0)
        try:
            old.unlink()
        except OSError:
            pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-cycle", type=int, default=2)
    ap.add_argument("--end-cycle", type=int, default=5)
    ap.add_argument("--init-ckpt", default=str(SAVE_DIR / "spatial_offside_c1.pt"))
    ap.add_argument("--updates-per-cycle", type=int, default=200)
    ap.add_argument("--mode", type=int, default=22, help="VecOffsideEnv opponent mix mode (22=Grandmaster Lab Mix, 20=legacy spatial mix)")
    ap.add_argument("--num-envs", type=int, default=3072)
    ap.add_argument("--minibatches", type=int, default=8)
    ap.add_argument("--gamma", type=float, default=0.9997)
    ap.add_argument("--spatial-ent-coef", type=float, default=0.00008)
    ap.add_argument("--coarse-explore-eps", type=float, default=0.015)
    ap.add_argument("--type-explore-eps", type=float, default=0.005)
    ap.add_argument("--eval-games", type=int, default=24)
    ap.add_argument("--no-drill-mix", action="store_true", default=False, help="Disable 15%% R11/R17/R21 drills (default: 85%% R1 + 15%% drills)")
    ap.add_argument("--dual-selfplay", action="store_true", default=False, help="Enable dual-learner self-play (default: off to preserve 37.5/62.5 bot mix)")
    ap.add_argument("--league-frac", type=float, default=0.5, help="Fraction of external P1 slots assigned to league snapshots (1.0=100%% frozen exploiter)")
    ap.add_argument("--save-dir", default=str(SAVE_DIR))
    ap.add_argument("--league-dir", default=str(LEAGUE_DIR))
    ap.add_argument("--log-file", default=str(LOG_FILE))
    ap.add_argument("--no-league-add", action="store_true", default=False, help="Do not copy new cycle checkpoints into league-dir (keeps frozen target intact for exploiter)")
    ap.add_argument("--ckpt-prefix", default="spatial_offside_c")
    ap.add_argument("--heatmap-prefix", default="offside_c")
    ap.add_argument("--heatmap-dir", default=str(ROOT / "replays" / "heatmaps"))
    ap.add_argument("--label-prefix", default="")
    ap.add_argument("--lr-max", type=float, default=1.8e-4)
    ap.add_argument("--lr-floor", type=float, default=8e-5)
    ap.add_argument("--ent-max", type=float, default=0.0020)
    ap.add_argument("--ent-floor", type=float, default=0.0008)
    ap.add_argument("--critic-warmup-updates", type=int, default=0, help="Critic-only warmup updates on start-cycle (prevents BC actor shock)")
    ap.add_argument("--vf-detach-trunk", action="store_true", default=False, help="Detach trunk from vf_loss")
    ap.add_argument("--no-async-ppo", action="store_true", default=False, help="Use exact on-policy sync GAE PPO")
    ap.add_argument("--bc-kl-ckpt", default="", help="Frozen BC anchor checkpoint for AlphaStar KL regularization")
    ap.add_argument("--bc-kl-coef", type=float, default=0.0, help="Forward KL(pi_BC || pi) coefficient")
    args = ap.parse_args()

    save_dir = Path(args.save_dir)
    league_dir = Path(args.league_dir)
    log_file = Path(args.log_file)
    save_dir.mkdir(parents=True, exist_ok=True)
    league_dir.mkdir(parents=True, exist_ok=True)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    if not log_file.exists():
        log_file.write_text(
            "# Offside v4 Unrestricted 2px Spatial (`30×40 × 8×8 = 76,800` spots) Training Log\n\n"
            "| Cycle | Upds | Time | Train WR | avgR | entT | entC | entF | GM | Greedy | ProFarm | FAO | NFM | HFI | NFI | TFW | CBM | NIV |\n"
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n",
            encoding="utf-8",
        )

    cur_ckpt = args.init_ckpt
    for cyc in range(args.start_cycle, args.end_cycle + 1):
        # Smooth entropy & LR schedule across cycles (2D ConvNet + Decoupled Factored PPO)
        ent_hi = max(args.ent_floor, args.ent_max * (0.85 ** (cyc - 1)))
        ent_lo = max(args.ent_floor * 0.625, (args.ent_max * 0.6) * (0.85 ** (cyc - 1)))
        sp_ent = max(0.008, 0.025 * (0.85 ** (cyc - 1)))
        lr_hi = max(args.lr_floor, args.lr_max * (0.92 ** (cyc - 1)))
        lr_lo = max(args.lr_floor * 0.625, (args.lr_max * (1.0 / 1.8)) * (0.92 ** (cyc - 1)))

        cmd = [
            PY, "-u", str(ROOT / "rl" / "train_spatial.py"),
            "--map-paths", "data/maps/offside.toml",
            "--cycle", str(cyc),
            "--league-dir", str(league_dir),
            "--league-frac", f"{args.league_frac:.4f}",
            "--save-dir", str(save_dir),
            "--mode", str(args.mode),
            "--num-envs", str(args.num_envs),
            "--rollout-steps", "128",
            "--updates", str(args.updates_per_cycle),
            "--ppo-epochs", "1",
            "--minibatches", str(args.minibatches),
            "--gamma", str(args.gamma),
            "--lr", f"{lr_hi:.2e}",
            "--lr-end", f"{lr_lo:.2e}",
            "--ent-coef", f"{ent_hi:.5f}",
            "--ent-coef-end", f"{ent_lo:.5f}",
            "--spatial-ent-mult", f"{sp_ent:.5f}",
            "--spatial-ent-coef", f"{args.spatial_ent_coef:.6f}",
            "--coarse-explore-eps", f"{args.coarse_explore_eps:.4f}",
            "--type-explore-eps", f"{args.type_explore_eps:.4f}",
            "--target-kl", "0.020",
            "--log-every", "20",
            "--save-every", "100",
            "--eval-games", str(args.eval_games),
        ]
        if cur_ckpt:
            cmd.extend(["--init-ckpt", cur_ckpt])
        if not args.no_drill_mix:
            cmd.append("--drill-mix")
        if not args.dual_selfplay:
            cmd.append("--no-dual-selfplay")
        if cyc == args.start_cycle and args.critic_warmup_updates > 0:
            cmd.extend(["--critic-warmup-updates", str(args.critic_warmup_updates)])
        if args.vf_detach_trunk:
            cmd.append("--vf-detach-trunk")
        if args.no_async_ppo:
            cmd.append("--no-async-ppo")
        if args.bc_kl_ckpt and args.bc_kl_coef > 0.0:
            cmd.extend(["--bc-kl-ckpt", args.bc_kl_ckpt, "--bc-kl-coef", f"{args.bc_kl_coef:.6f}"])
        if cyc > 1 and cur_ckpt:
            cmd.append("--resume")
        print(f"\n================ SPATIAL CYCLE {cyc} (ent={ent_hi:.4f}->{ent_lo:.4f}, sp={sp_ent:.4f}, lr={lr_hi:.1e}) ================", flush=True)
        t0 = time.perf_counter()
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=str(ROOT))
        last_upd_line = ""
        eval_line = ""
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            if line.startswith("upd="):
                last_upd_line = line.strip()
            elif line.startswith("[EVAL]"):
                eval_line = line.strip()
        rc = proc.wait()
        dur_m = (time.perf_counter() - t0) / 60.0
        if rc != 0:
            print(f"[RUNNER] Cycle {cyc} failed with exit code {rc}!", flush=True)
            sys.exit(rc)

        # Archive cycle checkpoint & optionally add to PFSP league
        arch = save_dir / f"{args.ckpt_prefix}{cyc}.pt"
        shutil.copy2(save_dir / "spatial_latest.pt", arch)
        if not args.no_league_add:
            shutil.copy2(arch, league_dir / f"spatial_c{cyc}.pt")
            _prune_league(league_dir, max_snaps=6)
        cur_ckpt = str(arch)

        # Parse metrics & append to markdown log
        def _rx(pat: str, txt: str, default: str = "-") -> str:
            m = re.search(pat, txt)
            return m.group(1) if m else default

        upd_s = _rx(r"upd=\s*(\d+)", last_upd_line)
        wr_s = _rx(r"WR=\s*([\d.]+)%", last_upd_line)
        avgr_s = _rx(r"avgR=\s*([\d.]+)", last_upd_line)
        entt_s = _rx(r"entT=\s*([\d.]+)", last_upd_line)
        entc_s = _rx(r"entC=\s*([\d.]+)", last_upd_line)
        entf_s = _rx(r"entF=\s*([\d.]+)", last_upd_line)

        def _ev(key: str) -> str:
            m = re.search(rf"{key}=([\d.]+)%\s*\(R([\d.]+)\)", eval_line)
            return f"{m.group(1)}% (R{m.group(2)})" if m else "-"

        gm_cell = _ev("Grandmaster")
        row = (
            f"| C{cyc} | {upd_s} | {dur_m:.1f}m | {wr_s}% | {avgr_s} | {entt_s} | {entc_s} | {entf_s} | "
            f"{gm_cell} | {_ev('GreedyBot')} | {_ev('ProFarm')} | {_ev('FarmAllOut')} | {_ev('NFM')} | {_ev('HFI')} | "
            f"{_ev('NFI')} | {_ev('TFW')} | {_ev('CBM')} | {_ev('NIV')} |\n"
        )
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(row)
        print(f"[RUNNER] Logged Cycle {cyc} -> {log_file}", flush=True)

        # Render CPU-only exact 2px spatial placement heatmap & update progression strip
        try:
            hm_env = os.environ.copy()
            hm_env["CUDA_VISIBLE_DEVICES"] = ""
            hm_dir = Path(args.heatmap_dir)
            hm_dir.mkdir(parents=True, exist_ok=True)
            hm_out = hm_dir / f"{args.heatmap_prefix}{cyc}_heatmap.png"
            prog_out = hm_dir / ("offside_progression.png" if args.heatmap_prefix == "offside_c" else f"{args.heatmap_prefix}progression.png")
            if args.label_prefix:
                hm_label = f"{args.label_prefix}{cyc}"
            elif args.heatmap_prefix == "offside_c":
                hm_label = f"Cycle {cyc}"
            else:
                hm_label = f"Exploiter E{cyc}"
            hm_cmd = [
                PY, "-u", str(ROOT / "scripts" / "render_spatial_heatmap.py"),
                "--ckpt", str(arch),
                "--out", str(hm_out),
                "--label", hm_label,
                "--progression-dir", str(hm_dir),
                "--progression-out", str(prog_out),
                "--device", "cpu",
            ]
            subprocess.run(hm_cmd, env=hm_env, cwd=str(ROOT), check=True)
            print(f"[RUNNER] Rendered heatmap -> {hm_out}", flush=True)
        except Exception as e:
            print(f"[RUNNER] Heatmap render failed (non-fatal): {e}", flush=True)


if __name__ == "__main__":
    main()
