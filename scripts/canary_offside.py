"""
Fast Single-Map Offside 256/256 Canary Lab + Automated Strategy Watchdog.

Uses the exact v3 Universal obs/pointer format (1002-dim, 63 actions) at a lean 256/256 size
so cycles complete in ~2-4 minutes on Offside while remaining 100% compatible with future
multi-map distillation / PFSP league training.

Player plays DFA-only against ALL strategies (mode=10: Dual-SP + PFSP + 12.5% ProFarmBot
+ 12.5% all 9 Phase-2 Meta Bots), with pure zero-shaping RL (--balanced-init from scratch),
full per-cycle strategy telemetry (Farm/Jugg/Ace/SMFC/GZ/SellDart/avgR/maxR), and an
automated anomaly watchdog that flags or rolls back regressions automatically.

Usage:
  .venv/Scripts/python.exe -u scripts/canary_offside.py --cycles 12
  # While running alongside live BTDB1 calibration, cap CPU threads to keep BTDB1 smooth:
  .venv/Scripts/python.exe -u scripts/canary_offside.py --cycles 12 --rayon-threads 6
"""

from __future__ import annotations

import argparse
from datetime import datetime
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import btdb_env
from rl.train_ppo import V3_OBS_DIM, build_sim2real_obs_mask
from scripts.overnight_v3_multimap import (
    ARCHIVE_DIR,
    META_BOT_BENCH,
    PYTHON,
    _eval_dtype,
    _prep_eval_map_table,
    ckpt_update,
    eval_h2h_v3,
    eval_vs_bot,
    load_any_policy,
)

DEFAULT_MAP = "data/maps/offside.toml"
DEFAULT_CKPT_DIR = "checkpoints_canary_offside_256"
DEFAULT_PREFIX = "canary_offside_256"
DEFAULT_LOG_MD = "logs/canary_offside_256_log.md"
V2_ANCHORS = ("v2_boosts_768_c13.pt", "v2_boosts_768_c25.pt")


def log(msg: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


@torch.no_grad()
def eval_strategy_audit(
    pol,
    mode: int,
    dev: torch.device,
    s2r: torch.Tensor,
    map_paths: list[str],
    n: int = 24,
) -> dict[str, float]:
    """
    Full R1 eval (mode=5 ProFarmBot, mode=6 NFI, or mode=0 self-mirror) recording
    WR, avgR, maxR, Farms, Jugg40%, Ace%, SMFC%, GZ%, SellDart/g, and ptr_gain.
    """
    env = btdb_env.VecOffsideEnv(
        "data", n, 5, 20000, mode, 0.0, False, map_paths, 0, True, False
    )
    dt = pol.actor.weight.dtype
    s2r_dt = s2r if s2r.dtype == dt else s2r.to(dt)
    use_map_ids = _prep_eval_map_table(env, dev, dt, pol)
    use_bf16_io = (
        (dt == torch.bfloat16)
        and hasattr(env, "step_into_bf16")
        and hasattr(env, "reset_into_bf16")
    )
    is_mirror = mode == 0

    hx0 = pol.init_hidden(n, dev, dtype=dt)
    hx1 = pol.init_hidden(n, dev, dtype=dt) if is_mirror else None
    dm = np.zeros(n, dtype=np.bool_)
    w = np.zeros(n, dtype=np.float32)
    r = np.zeros(n, dtype=np.int32)

    place_farm = np.zeros(n, dtype=np.int32)
    upg_farm_p1 = np.zeros(n, dtype=np.int32)
    place_ace = np.zeros(n, dtype=np.int32)
    place_dart = np.zeros(n, dtype=np.int32)
    sell_dart = np.zeros(n, dtype=np.int32)
    used_smfc = np.zeros(n, dtype=np.bool_)
    used_gz = np.zeros(n, dtype=np.bool_)
    max_farms = np.zeros(n, dtype=np.int32)
    reached_jugg = np.zeros(n, dtype=np.bool_)

    if use_bf16_io:
        h_o0 = torch.empty((n, env.obs_dim), dtype=torch.uint16, pin_memory=True)
        h_m0 = torch.empty((n, env.num_actions), dtype=torch.bool, pin_memory=True)
        h_o1 = torch.empty((n, env.obs_dim), dtype=torch.uint16, pin_memory=True) if is_mirror else None
        h_m1 = torch.empty((n, env.num_actions), dtype=torch.bool, pin_memory=True) if is_mirror else None
        h_mid = torch.empty((n,), dtype=torch.int64, pin_memory=True)
        np_o0, np_m0, np_mid = h_o0.numpy(), h_m0.numpy(), h_mid.numpy()
        np_o1 = h_o1.numpy() if h_o1 is not None else None
        np_m1 = h_m1.numpy() if h_m1 is not None else None
        np_r0 = np.zeros(n, dtype=np.float32)
        np_dn = np.zeros(n, dtype=np.float32)
        np_rnd = np.zeros(n, dtype=np.int32)
        np_win = np.zeros(n, dtype=np.int32)
        env.reset_into_bf16(np_o0, np_m0, np_o1, np_m1, np_mid if use_map_ids else None)
        d_dn = torch.zeros((n,), dtype=torch.float32, device=dev)
        noise_buf = torch.empty((n, 192), dtype=dt, device=dev)

        for _ in range(3600):
            ot0 = h_o0.view(torch.bfloat16).to(dev, non_blocking=True)
            ot0.mul_(s2r_dt)
            ot0[:, 28:220].mul_(noise_buf.uniform_(0.85, 1.15))
            mt0 = h_m0.to(dev, non_blocking=True)
            mid_t = h_mid.to(dev, non_blocking=True) if use_map_ids else None
            a0, hx0 = pol.act_only_step_inf(ot0, mt0, hx0, d_dn, map_ids=mid_t)
            a0_np = a0.cpu().numpy()

            a1_np = None
            if is_mirror:
                ot1 = h_o1.view(torch.bfloat16).to(dev, non_blocking=True)
                ot1.mul_(s2r_dt)
                ot1[:, 28:220].mul_(noise_buf.uniform_(0.85, 1.15))
                mt1 = h_m1.to(dev, non_blocking=True)
                a1, hx1 = pol.act_only_step_inf(ot1, mt1, hx1, d_dn, map_ids=mid_t)
                a1_np = a1.cpu().numpy()

            active = ~dm
            for i in np.flatnonzero(active):
                ai = int(a0_np[i])
                if 1 <= ai <= 16:
                    place_dart[i] += 1
                elif ai == 17:
                    place_farm[i] += 1
                elif 18 <= ai <= 21:
                    place_ace[i] += 1
                elif ai == 24:
                    upg_farm_p1[i] += 1
                elif ai == 29:
                    sell_dart[i] += 1
                elif ai == 32:
                    used_smfc[i] = True
                elif ai == 33:
                    used_gz[i] = True

            done_c = env.step_into_bf16(
                a0_np, a1_np, np_o0, np_m0, np_r0, np_dn, np_rnd, np_win, np_o1, np_m1,
                np_mid if use_map_ids else None,
            )
            tw = (np_o0[:, 220:508].astype(np.uint32) << 16).view(np.float32).reshape(n, 24, 12)
            for i in np.flatnonzero(active):
                pres = tw[i, :, 0] > 0.5
                is_dart = pres & (tw[i, :, 1] > 0.5)
                is_farm = pres & (tw[i, :, 2] > 0.5)
                if np.any(is_dart & (tw[i, :, 6] > 0.9)):
                    reached_jugg[i] = True
                nf = int(is_farm.sum())
                if nf > max_farms[i]:
                    max_farms[i] = nf

            if done_c:
                d_dn.copy_(torch.from_numpy(np_dn), non_blocking=True)
                nw = (np_dn > 0.5) & (~dm)
                if nw.any():
                    for i in np.flatnonzero(nw):
                        wi = int(np_win[i])
                        w[i] = 1.0 if wi == 1 else (0.5 if wi == 0 else 0.0)
                        r[i] = int(np_rnd[i])
                    dm |= nw
                    if dm.all():
                        break
            else:
                d_dn.zero_()
    else:
        o0, m0, o1, m1 = env.reset()
        dummy = np.zeros(n, dtype=np.int64)
        for _ in range(3600):
            ot0 = torch.from_numpy(o0).to(device=dev, dtype=dt) * s2r_dt
            ot0[:, 28:220] *= torch.empty((n, 192), device=dev, dtype=dt).uniform_(0.85, 1.15)
            a0, _, _, hx0 = pol.act(ot0, torch.from_numpy(m0).to(dev), hx0, deterministic=False)
            a0_np = a0.cpu().numpy()
            if is_mirror:
                ot1 = torch.from_numpy(o1).to(device=dev, dtype=dt) * s2r_dt
                ot1[:, 28:220] *= torch.empty((n, 192), device=dev, dtype=dt).uniform_(0.85, 1.15)
                a1, _, _, hx1 = pol.act(ot1, torch.from_numpy(m1).to(dev), hx1, deterministic=False)
                a1_np = a1.cpu().numpy()
            else:
                a1_np = dummy
            active = ~dm
            for i in np.flatnonzero(active):
                ai = int(a0_np[i])
                if 1 <= ai <= 16:
                    place_dart[i] += 1
                elif ai == 17:
                    place_farm[i] += 1
                elif 18 <= ai <= 21:
                    place_ace[i] += 1
                elif ai == 24:
                    upg_farm_p1[i] += 1
                elif ai == 29:
                    sell_dart[i] += 1
                elif ai == 32:
                    used_smfc[i] = True
                elif ai == 33:
                    used_gz[i] = True
            res = env.step(a0_np, a1_np)
            o0, m0, o1, m1 = res[0], res[1], res[2], res[3]
            tw = o0[:, 220:508].reshape(n, 24, 12)
            for i in np.flatnonzero(active):
                pres = tw[i, :, 0] > 0.5
                is_dart = pres & (tw[i, :, 1] > 0.5)
                is_farm = pres & (tw[i, :, 2] > 0.5)
                if np.any(is_dart & (tw[i, :, 6] > 0.9)):
                    reached_jugg[i] = True
                nf = int(is_farm.sum())
                if nf > max_farms[i]:
                    max_farms[i] = nf
            nw = (res[6] > 0.5) & (~dm)
            if nw.any():
                for i in np.flatnonzero(nw):
                    wi = int(res[8][i])
                    w[i] = 1.0 if wi == 1 else (0.5 if wi == 0 else 0.0)
                    r[i] = int(res[7][i])
                dm |= nw
                if dm.all():
                    break

    pgain = float(pol.ptr_gain.detach().float().item()) if hasattr(pol, "ptr_gain") else 0.0
    return {
        "wr": 100.0 * float(w.mean()),
        "avg_r": float(r.mean()),
        "max_r": float(r.max()) if n > 0 else 0.0,
        "place_dart": float(place_dart.mean()),
        "sell_dart": float(sell_dart.mean()),
        "place_farm": float(place_farm.mean()),
        "upg_farm_p1": float(upg_farm_p1.mean()),
        "max_farms": float(max_farms.mean()),
        "place_ace": float(place_ace.mean()),
        "jugg40_pct": 100.0 * float(reached_jugg.mean()),
        "smfc_pct": 100.0 * float(used_smfc.mean()),
        "gz_pct": 100.0 * float(used_gz.mean()),
        "pgain": pgain,
    }


def run_train_capture(args_list: list[str], desc: str, rayon_threads: int = 0) -> dict[str, float]:
    """Run rl/train_ppo.py, stream output live, and parse PPO health telemetry for watchdog."""
    cmd = [PYTHON, "-u", str(ROOT / "rl" / "train_ppo.py")] + args_list
    env = os.environ.copy()
    if rayon_threads > 0:
        env["RAYON_NUM_THREADS"] = str(rayon_threads)
    log(f"START {desc}")
    t0 = time.time()
    proc = subprocess.Popen(
        cmd,
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    tail_ent: list[float] = []
    tail_pg: list[float] = []
    tail_vf: list[float] = []
    tail_sps: list[float] = []
    re_line = re.compile(
        r"upd=\s*\d+.*?sps=([\d,]+).*?pg=([+-]?\d+\.\d+).*?vf=(\d+\.\d+).*?ent=(\d+\.\d+)",
        re.IGNORECASE,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        m = re_line.search(line)
        if m:
            tail_sps.append(float(m.group(1).replace(",", "")))
            tail_pg.append(abs(float(m.group(2))))
            tail_vf.append(float(m.group(3)))
            tail_ent.append(float(m.group(4)))
    rc = proc.wait()
    elapsed_m = (time.time() - t0) / 60.0
    log(f"DONE  {desc} (rc={rc}, {elapsed_m:.1f}m)")
    if rc != 0:
        raise RuntimeError(f"{desc} failed with exit code {rc}")
    k = min(3, len(tail_ent))
    return {
        "elapsed_m": elapsed_m,
        "sps": float(np.mean(tail_sps[-k:])) if k else 0.0,
        "pg": float(np.mean(tail_pg[-k:])) if k else 0.0,
        "vf": float(np.mean(tail_vf[-k:])) if k else 0.0,
        "ent": float(np.mean(tail_ent[-k:])) if k else 1.0,
    }


def next_cycle(prefix: str) -> int:
    best = 0
    for p in ARCHIVE_DIR.glob(f"{prefix}_c*.pt"):
        m = re.match(rf"^{re.escape(prefix)}_c(\d+)\.pt$", p.name)
        if m:
            best = max(best, int(m.group(1)))
    return best + 1


def cycle_hyperparams(cyc: int, args: argparse.Namespace) -> tuple[float, float, float, int]:
    """Returns (lr, ent_start, ent_end, lr_warmup) for fast single-map from-scratch convergence."""
    if cyc == 1:
        return (args.lr_start, args.ent_c1, args.ent_c1_end, 25)
    if cyc <= 5:
        return (args.lr_mid, args.ent_mid, args.ent_mid_end, 15)
    return (args.lr_late, args.ent_late, args.ent_late_end, 15)


def main() -> None:
    ap = argparse.ArgumentParser(description="Offside 256/256 Single-Map Canary Lab + Watchdog")
    ap.add_argument("--map", type=str, default=DEFAULT_MAP)
    ap.add_argument("--ckpt-dir", type=str, default=DEFAULT_CKPT_DIR)
    ap.add_argument("--prefix", type=str, default=DEFAULT_PREFIX)
    ap.add_argument("--log-md", type=str, default=DEFAULT_LOG_MD)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--gru-dim", type=int, default=256)
    ap.add_argument("--cycles", type=int, default=12)
    ap.add_argument("--start-cycle", type=int, default=0)
    ap.add_argument("--cycle-updates", type=int, default=500, help="Updates per fast canary cycle (~2-4m)")
    ap.add_argument("--num-envs", type=int, default=3072)
    ap.add_argument("--num-minibatches", type=int, default=8)
    ap.add_argument("--rollout-steps", type=int, default=128)
    ap.add_argument("--ppo-epochs", type=int, default=1)
    ap.add_argument("--async-ppo", action="store_true", default=True)
    ap.add_argument("--no-async-ppo", dest="async_ppo", action="store_false")
    ap.add_argument("--eval-games", type=int, default=24)
    ap.add_argument("--rayon-threads", type=int, default=0, help="Cap RAYON_NUM_THREADS (e.g. 6 alongside live BTDB1)")
    ap.add_argument("--lr-start", type=float, default=3.0e-4)
    ap.add_argument("--lr-mid", type=float, default=1.5e-4)
    ap.add_argument("--lr-late", type=float, default=8.0e-5)
    ap.add_argument("--ent-c1", type=float, default=0.0040)
    ap.add_argument("--ent-c1-end", type=float, default=0.0010)
    ap.add_argument("--ent-mid", type=float, default=0.0008)
    ap.add_argument("--ent-mid-end", type=float, default=0.0002)
    ap.add_argument("--ent-late", type=float, default=0.00025)
    ap.add_argument("--ent-late-end", type=float, default=0.00008)
    ap.add_argument("--gamma", type=float, default=0.9992, help="Discount factor (0.9992 keeps R18 credit ~38%% at 4Hz)")
    ap.add_argument("--gae-lambda", type=float, default=0.97, help="GAE lambda for long-horizon credit assignment")
    ap.add_argument("--critic-warmup-first", type=int, default=0, help="Critic-only warmup updates on start_cycle (e.g. 25 on gamma change)")
    ap.add_argument("--exploiter", action="store_true", default=True, help="Run exploiter before each cycle >= 2")
    ap.add_argument("--no-exploiter", dest="exploiter", action="store_false")
    ap.add_argument("--exploit-every", type=int, default=1, help="Run exploiter every N cycles starting on start_cycle (e.g. 2 = exploit/consolidate cadence)")
    ap.add_argument("--fresh-exploiter", action="store_true", default=False, help="Seed exploiter from scratch (--balanced-init)")
    ap.add_argument("--challenger-seed", type=str, default="", help="Persistent distinct-basin challenger seed (e.g. c19 Juggernaut)")
    ap.add_argument("--exploit-updates", type=int, default=350, help="Max updates for exploiter (~2-3m at 1.2M SPS)")
    ap.add_argument("--exploit-gate-wr", type=float, default=60.0, help="Min R1 H2H WR vs champ to admit exploiter")
    ap.add_argument("--exploit-lr", type=float, default=0.0, help="Optional LR override for exploiter (0 = default)")
    ap.add_argument("--exploit-ent", type=float, default=0.0, help="Optional start entropy override for exploiter (0 = default)")
    ap.add_argument("--exploit-ent-end", type=float, default=0.0, help="Optional end entropy override for exploiter (0 = default)")
    ap.add_argument("--hard-bot-stage1", action="store_true", default=False, help="Use mode=16 (50% ProFarm+FarmAllOut+NFI+NFM+NIV + 25% Dual-SP + 25% PFSP) instead of mode=10")
    ap.add_argument("--dfa-macro-lab", action="store_true", default=False, help="Use mode=18 (25% ProFarm + 25% FarmAllOut + 25% Dual-SP + 25% PFSP)")
    ap.add_argument("--no-drills", action="store_true", default=False, help="Disable R11/R17/R21 drills (100% R1 full games, prevents short-drill gradient skew)")
    ap.add_argument("--dual-selfplay", action="store_true", default=False, help="Enable dual-player symmetric mirror learning (double-weights mirrors; OFF by default in mixed bot+league labs)")
    ap.add_argument("--no-dual-selfplay", dest="dual_selfplay", action="store_false")
    ap.add_argument("--watchdog-stop", action="store_true", default=True, help="Auto-rollback & halt on severe collapse")
    ap.add_argument("--no-watchdog-stop", dest="watchdog_stop", action="store_false")
    args = ap.parse_args()

    map_path = ROOT / args.map
    if not map_path.exists():
        raise FileNotFoundError(f"Map TOML not found: {map_path}")
    map_paths = [str(map_path)]

    ckpt_dir = ROOT / args.ckpt_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    log_md = ROOT / args.log_md
    log_md.parent.mkdir(parents=True, exist_ok=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eval_dt = _eval_dtype(dev)
    s2r_v3 = build_sim2real_obs_mask(V3_OBS_DIM, dev, eval_dt)
    s2r_v2 = build_sim2real_obs_mask(796, dev, eval_dt)

    start_cyc = args.start_cycle if args.start_cycle > 0 else next_cycle(args.prefix)
    end_cyc = start_cyc + args.cycles - 1
    latest = ckpt_dir / "latest_gru.pt"

    mode_label = (
        "mode=18 (DFA Macro Lab: 25% ProFarm + 25% FarmAllOut + 50% SP/PFSP)"
        if args.dfa_macro_lab
        else (
            "mode=16 (Hard-Bot Stage-1: 25% ProFarm + 25% FarmAllOut + 25% NFM/HFI/NFI/NIV/CBM/TFW + 25% SP/PFSP)"
            if args.hard_bot_stage1
            else "mode=10 (DFA vs All Strategies)"
        )
    )
    log(
        f"Offside Canary Lab ready | prefix={args.prefix} | arch=v3 {args.hidden}/{args.gru_dim} | "
        f"map={map_path.name} | {mode_label} | cycles={start_cyc}..{end_cyc} | "
        f"{args.num_envs}env/mb{args.num_minibatches}/ep{args.ppo_epochs}x{args.cycle_updates} | "
        f"gamma={args.gamma} lam={args.gae_lambda} | async_ppo={args.async_ppo} | rayon={args.rayon_threads or 'default'}"
    )

    best_meta_wr = 0.0
    best_profarm_wr = 0.0

    for cyc in range(start_cyc, end_cyc + 1):
        is_fresh = (cyc == 1) and (not latest.exists())
        base_upd = 0 if is_fresh else ckpt_update(latest)
        prev_champ = ARCHIVE_DIR / f"{args.prefix}_c{cyc - 1}.pt"
        if (not is_fresh) and (not prev_champ.exists()):
            shutil.copy2(latest, prev_champ)

        lr, ent_s, ent_e, warmup = cycle_hyperparams(cyc, args)
        admitted_exp = "none"

        # Optional Exploiter: supports (a) persistent distinct-basin challenger (--challenger-seed),
        # (b) fresh-init AlphaStar exploiter (--fresh-exploiter), or (c) self-seeded R1 exploiter.
        if args.exploiter and (not is_fresh) and args.exploit_updates > 0 and ((cyc - start_cyc) % max(1, args.exploit_every) == 0):
            use_challenger = bool(args.challenger_seed)
            exp_tag = "macro" if use_challenger else ("fresh" if args.fresh_exploiter else "r1")
            exp_out = ckpt_dir / f"league_exploiter_c{cyc}_{exp_tag}.pt"
            exp_dir = ckpt_dir / f"tmp_exp_c{cyc}"
            challenger_persist = ckpt_dir / "challenger_macro.pt"
            if use_challenger:
                if not challenger_persist.exists():
                    seed_p = ROOT / args.challenger_seed
                    if not seed_p.exists():
                        raise FileNotFoundError(f"Challenger seed not found: {seed_p}")
                    shutil.copy2(seed_p, challenger_persist)
                    log(f"Initialized persistent challenger {challenger_persist.name} from {seed_p.name}")
                exp_resume_p = challenger_persist
                exp_base_upd = ckpt_update(exp_resume_p)
                exp_total_upd = exp_base_upd + args.exploit_updates
            elif args.fresh_exploiter:
                exp_resume_p = None
                exp_total_upd = args.exploit_updates
            else:
                exp_resume_p = latest
                exp_total_upd = base_upd + args.exploit_updates

            exp_lr = args.exploit_lr if args.exploit_lr > 0 else (3.0e-4 if args.fresh_exploiter else (1.2e-4 if use_challenger else 1.0e-4))
            exp_ent = args.exploit_ent if args.exploit_ent > 0 else (0.004 if args.fresh_exploiter else (0.0005 if use_challenger else 0.0004))
            exp_ent_end = args.exploit_ent_end if args.exploit_ent_end > 0 else (0.0005 if args.fresh_exploiter else 0.0001)
            exp_args = [
                "--v3",
                "--maps", args.map,
                "--synthetic-maps", "0",
                "--sim2real",
                "--num-envs", str(args.num_envs),
                "--num-minibatches", str(args.num_minibatches),
                "--rollout-steps", str(args.rollout_steps),
                "--ppo-epochs", str(args.ppo_epochs),
                "--pipeline",
                "--shaping-start", "0.0", "--shaping-end", "0.0",
                "--hidden", str(args.hidden), "--gru-dim", str(args.gru_dim),
                "--lr", f"{exp_lr:.6g}",
                "--gamma", f"{args.gamma:.6g}",
                "--gae-lambda", f"{args.gae_lambda:.6g}",
                "--lr-warmup-updates", "25" if args.fresh_exploiter else "20",
                "--vf-coef", "0.5",
                "--target-kl", "0.015",
                "--ent-coef", f"{exp_ent:.6g}",
                "--ent-coef-end", f"{exp_ent_end:.6g}",
                "--curriculum-updates", "0",
                "--total-updates", str(exp_total_upd),
                "--fresh-schedule",
                "--exploiter-target", str(latest),
                "--exploiter-out", str(exp_out),
                "--exploiter-stop-wr", "85.0",
                "--exploiter-stop-streak", "2",
                "--exploiter-fail-wr", "0.0" if (args.fresh_exploiter or use_challenger) else "25.0",
                "--save-every", "250",
                "--log-every", "50",
                "--ckpt-dir", str(exp_dir),
                "--run-name", f"{args.prefix}_c{cyc}_exp_{exp_tag}",
            ]
            if use_challenger:
                if args.no_drills:
                    exp_args.append("--no-drills")
                exp_args.extend(["--critic-warmup-updates", "20", "--resume", str(exp_resume_p)])
            elif args.fresh_exploiter:
                if args.no_drills:
                    exp_args.append("--no-drills")
                exp_args.append("--balanced-init")
            else:
                exp_args.extend(["--no-drills", "--critic-warmup-updates", "20", "--resume", str(latest)])
            exp_args.append("--async-ppo" if args.async_ppo else "--no-async-ppo")
            exp_label = "Persistent Challenger" if use_challenger else ("Fresh-Init Exploiter" if args.fresh_exploiter else "R1 Exploiter")
            run_train_capture(exp_args, f"Canary C{cyc} {exp_label}", rayon_threads=args.rayon_threads)
            # Persist challenger progress across cycles even if it hasn't hit the R1 gate yet!
            if use_challenger:
                ch_src = exp_out if exp_out.exists() else (exp_dir / "latest_gru.pt")
                if ch_src.exists():
                    shutil.copy2(ch_src, challenger_persist)
            if exp_out.exists():
                epol, _, _ = load_any_policy(exp_out, dev)
                cpol, _, _ = load_any_policy(latest, dev)
                ewr, er = eval_h2h_v3(
                    epol, cpol, V3_OBS_DIM, dev, s2r_v3, s2r_v3, map_paths, 0, n=args.eval_games, drill=False
                )
                ewr_d, er_d = eval_h2h_v3(
                    epol, cpol, V3_OBS_DIM, dev, s2r_v3, s2r_v3, map_paths, 0, n=args.eval_games, drill=True
                )
                ep_audit = eval_strategy_audit(epol, 5, dev, s2r_v3, map_paths, n=12)
                del epol, cpol
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
                strat_tag = f"PF={ep_audit['wr']:.0f}% F={ep_audit['place_farm']:.1f} J={ep_audit['jugg40_pct']:.0f}% A={ep_audit['place_ace']:.1f}"
                if ewr >= args.exploit_gate_wr or ((use_challenger or args.fresh_exploiter) and ewr_d >= 75.0 and ewr >= 45.0):
                    admitted_exp = f"{exp_out.name} (R1={ewr:.1f}% R{er:.1f}, Dr={ewr_d:.1f}% R{er_d:.1f}, {strat_tag})"
                    log(f"  ADMITTED {admitted_exp} into PFSP pool!")
                else:
                    exp_out.unlink(missing_ok=True)
                    admitted_exp = f"dropped (R1={ewr:.1f}%, Dr={ewr_d:.1f}%, {strat_tag})"
                    log(f"  DROPPED {exp_out.name}: {admitted_exp}")
            shutil.rmtree(exp_dir, ignore_errors=True)

        log(
            f"================ CANARY CYCLE {cyc} (upd {base_upd} -> {base_upd + args.cycle_updates}, "
            f"lr={lr:.1e}, ent={ent_s}->{ent_e}) ================"
        )

        train_args = [
            "--v3",
            "--dfa-macro-lab" if args.dfa_macro_lab else ("--hard-bot-stage1" if args.hard_bot_stage1 else "--multi-loadout"),
            "--maps", args.map,
            "--synthetic-maps", "0",
            "--sim2real",
            "--num-envs", str(args.num_envs),
            "--num-minibatches", str(args.num_minibatches),
            "--rollout-steps", str(args.rollout_steps),
            "--ppo-epochs", str(args.ppo_epochs),
            "--pipeline",
            "--shaping-start", "0.0", "--shaping-end", "0.0",
            "--hidden", str(args.hidden), "--gru-dim", str(args.gru_dim),
            "--lr", f"{lr:.6g}",
            "--gamma", f"{args.gamma:.6g}",
            "--gae-lambda", f"{args.gae_lambda:.6g}",
            "--lr-warmup-updates", str(warmup),
            "--critic-warmup-updates", str(args.critic_warmup_first if cyc == start_cyc else 0),
            "--vf-coef", "0.5",
            "--target-kl", "0.015",
            "--ent-coef", f"{ent_s:.6g}", "--ent-coef-end", f"{ent_e:.6g}",
            "--curriculum-updates", "0",
            "--total-updates", str(base_upd + args.cycle_updates),
            "--fresh-schedule",
            "--save-every", "250",
            "--league-save-every", str(max(125, args.cycle_updates // 3)),
            "--log-every", "50",
            "--ckpt-dir", str(ckpt_dir),
            "--eval-replay", f"replays/{args.prefix}_c{cyc}.json",
            "--run-name", f"{args.prefix}_c{cyc}",
        ]
        if args.dual_selfplay:
            train_args.append("--dual-selfplay")
        if args.no_drills:
            train_args.append("--no-drills")
        if is_fresh:
            train_args.append("--balanced-init")
        else:
            train_args.extend(["--resume", str(latest)])
        train_args.append("--async-ppo" if args.async_ppo else "--no-async-ppo")

        health = run_train_capture(train_args, f"Canary C{cyc}", rayon_threads=args.rayon_threads)

        arch_path = ARCHIVE_DIR / f"{args.prefix}_c{cyc}.pt"
        shutil.copy2(latest, arch_path)

        # Full strategy & benchmark audit on Offside (~5-10s on GPU BF16)
        pol, _, _ = load_any_policy(arch_path, dev)
        mir = eval_strategy_audit(pol, 0, dev, s2r_v3, map_paths, n=args.eval_games)
        pf = eval_strategy_audit(pol, 5, dev, s2r_v3, map_paths, n=args.eval_games)
        fao = eval_strategy_audit(pol, 17, dev, s2r_v3, map_paths, n=args.eval_games)
        nfi = eval_strategy_audit(pol, 6, dev, s2r_v3, map_paths, n=args.eval_games)

        meta_rows: list[tuple[str, float, float]] = [("NFI", nfi["wr"], nfi["avg_r"])]
        for mode_id, tag in META_BOT_BENCH:
            if tag == "NFI":
                continue
            wr_b, r_b = eval_vs_bot(pol, mode_id, dev, s2r_v3, map_paths, 0, n=args.eval_games)
            meta_rows.append((tag, wr_b, r_b))
        meta_avg = float(np.mean([x[1] for x in meta_rows]))
        weakest = min(meta_rows, key=lambda x: x[1])

        prev_str = "n/a (Cycle 1)"
        if prev_champ.exists():
            prev_pol, prev_dim, _ = load_any_policy(prev_champ, dev)
            wr_p, r_p = eval_h2h_v3(pol, prev_pol, prev_dim, dev, s2r_v3, s2r_v3, map_paths, 0, n=args.eval_games, drill=False)
            wr_pd, r_pd = eval_h2h_v3(pol, prev_pol, prev_dim, dev, s2r_v3, s2r_v3, map_paths, 0, n=args.eval_games, drill=True)
            prev_str = f"R1 **{wr_p:.1f}%** (R{r_p:.1f}) | Drill **{wr_pd:.1f}%** (R{r_pd:.1f})"
            del prev_pol

        v2_r1_strs, v2_dr_strs = [], []
        for anc in V2_ANCHORS:
            ap_p = ARCHIVE_DIR / anc
            if ap_p.exists():
                vp, vdim, _ = load_any_policy(ap_p, dev)
                w1, r1 = eval_h2h_v3(pol, vp, vdim, dev, s2r_v3, s2r_v2, None, 0, n=args.eval_games, drill=False)
                wd, rd = eval_h2h_v3(pol, vp, vdim, dev, s2r_v3, s2r_v2, None, 0, n=args.eval_games, drill=True)
                v2_r1_strs.append(f"{anc}: {w1:.1f}% (R{r1:.1f})")
                v2_dr_strs.append(f"{anc}: {wd:.1f}% (R{rd:.1f})")
                del vp

        del pol
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        # Automated anomaly watchdog
        warnings: list[str] = []
        severe: list[str] = []
        if health["ent"] < 0.08:
            severe.append(f"entropy collapse (ent={health['ent']:.3f} < 0.08)")
        if health["pg"] > 0.006:
            severe.append(f"PPO instability (|pg|={health['pg']:.4f} > 0.006)")
        if health["vf"] > 1.5:
            warnings.append(f"elevated vf loss ({health['vf']:.2f})")
        if mir["sell_dart"] > 18.0 or pf["sell_dart"] > 18.0:
            warnings.append(f"SellDart churn (mirror={mir['sell_dart']:.1f}/g, ProFarm={pf['sell_dart']:.1f}/g)")
        if cyc >= 3 and pf["max_farms"] < 0.05 and mir["max_farms"] < 0.05:
            warnings.append("0 Farms placed (pure Dart/Ace eco equilibrium)")
        if best_meta_wr >= 40.0 and (best_meta_wr - meta_avg) > 15.0 and pf["wr"] <= best_profarm_wr:
            severe.append(f"Meta Bot WR crash ({meta_avg:.1f}% vs best {best_meta_wr:.1f}%)")
        if best_profarm_wr >= 50.0 and (best_profarm_wr - pf["wr"]) > 35.0:
            if meta_avg < best_meta_wr - 5.0:
                severe.append(f"Joint ProFarm+Meta WR crash (ProFarm {pf['wr']:.1f}% vs {best_profarm_wr:.1f}%, Meta {meta_avg:.1f}%)")
            else:
                warnings.append(f"ProFarmBot pivot dip ({pf['wr']:.1f}% vs best {best_profarm_wr:.1f}%, Meta={meta_avg:.1f}%)")

        best_meta_wr = max(best_meta_wr, meta_avg)
        best_profarm_wr = max(best_profarm_wr, pf["wr"])

        status_line = "OK"
        if severe:
            status_line = "SEVERE: " + "; ".join(severe)
        elif warnings:
            status_line = "WARN: " + "; ".join(warnings)

        meta_str = ", ".join(f"{t}={w:.0f}%(R{r:.1f})" for t, w, r in meta_rows)
        summary = (
            f"## Canary Cycle {cyc} ({datetime.now().strftime('%Y-%m-%d %H:%M')}) — `{arch_path.name}` (upd={base_upd + args.cycle_updates}, {health['elapsed_m']:.1f}m, {health['sps']/1e6:.2f}M SPS)\n"
            f"- Health: `pg={health['pg']:.4f}` `vf={health['vf']:.3f}` `ent={health['ent']:.3f}` `pgain={pf['pgain']:.2f}` | Exploiter: `{admitted_exp}` | Watchdog: **{status_line}**\n"
            f"- vs Prior Champ: {prev_str}\n"
            f"- Mirror: avgR={mir['avg_r']:.2f} (max R{mir['max_r']:.0f}) | Farm={mir['place_farm']:.2f} (max {mir['max_farms']:.2f}) | Jugg40={mir['jugg40_pct']:.0f}% | Ace={mir['place_ace']:.2f} | SMFC={mir['smfc_pct']:.0f}% GZ={mir['gz_pct']:.0f}% | SellD={mir['sell_dart']:.1f}/g\n"
            f"- vs ProFarmBot: **{pf['wr']:.1f}%** (R{pf['avg_r']:.1f}, max R{pf['max_r']:.0f}) | Farm={pf['place_farm']:.2f} (max {pf['max_farms']:.2f}) | Jugg40={pf['jugg40_pct']:.0f}% | Ace={pf['place_ace']:.2f} | SMFC={pf['smfc_pct']:.0f}% GZ={pf['gz_pct']:.0f}% | SellD={pf['sell_dart']:.1f}/g\n"
            f"- vs FarmAllOut: **{fao['wr']:.1f}%** (R{fao['avg_r']:.1f}, max R{fao['max_r']:.0f}) | Farm={fao['place_farm']:.2f} (max {fao['max_farms']:.2f}) | Jugg40={fao['jugg40_pct']:.0f}% | Ace={fao['place_ace']:.2f} | SMFC={fao['smfc_pct']:.0f}% GZ={fao['gz_pct']:.0f}% | SellD={fao['sell_dart']:.1f}/g\n"
            f"- vs Meta Bots (avg **{meta_avg:.1f}%**, weakest `{weakest[0]}={weakest[1]:.0f}%`): {meta_str}\n"
            f"- vs Offside v2 R1: {', '.join(v2_r1_strs) if v2_r1_strs else 'n/a'} | Drill: {', '.join(v2_dr_strs) if v2_dr_strs else 'n/a'}\n\n"
        )
        with log_md.open("a", encoding="utf-8") as f:
            f.write(summary)
        log(summary.strip())

        if severe and args.watchdog_stop:
            if prev_champ.exists():
                shutil.copy2(prev_champ, latest)
                log(f"[WATCHDOG] Rolled back {latest.name} -> {prev_champ.name} and halting cleanly.")
            else:
                log("[WATCHDOG] Severe anomaly on Cycle 1; halting cleanly.")
            break


if __name__ == "__main__":
    main()
