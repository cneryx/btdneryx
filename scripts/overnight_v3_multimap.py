"""
Autonomous Multi-Map + Multi-Loadout v3 Universal DFA Exploiter & PFSP League Orchestrator.

Runs continuous fast-turnover cycles on calibrated real BTDB1 maps (`data/maps/*.toml`) +
procedural synthetic maps, optionally mixing Phase-2 authentic BTDB1 opponent loadouts
(Ninja-Farm-Ice, Tack-Farm-Wiz, Boat-Farm-Wiz, Ninja-Farm-Mortar):

  1. Scout current v3 champion vs active PFSP pool -> pick 3 multi-basin exploiter seeds:
     (self, #1 worst matchup, #2 worst matchup).
  2. Train up to 3 exploiters with 175M-step cap & 90% x 2 sustained early-stop.
  3. Gate exploiters on the multi-map pool -> admit candidates with >= 60% WR vs champion.
  4. Run Main League Cycle (Dual-SP + PFSP + optional Phase-2 Meta Loadout Bots).
  5. Benchmark new champion vs prior champion, held-out synthetic maps, Phase-2 Meta Bots,
     and frozen v2 Offside champions (`v2_boosts_768_c25.pt`, `v2_boosts_768_c13.pt`).
  6. Archive champion (`checkpoints_archive/v3_multimap_c{N}.pt`) and append scoreboard
     to `logs/v3_multimap_log.md`.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta
import json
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
from rl.train_ppo import (
    V3_OBS_DIM,
    build_policy,
    build_sim2real_obs_mask,
    _resolve_map_paths,
)

PYTHON = str(ROOT / ".venv" / "Scripts" / "python.exe")
ARCHIVE_DIR = ROOT / "checkpoints_archive"
LOG_MD = ROOT / "logs" / "v3_multimap_log.md"


def log(msg: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def _eval_dtype(dev: torch.device) -> torch.dtype:
    return torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32


def load_any_policy(path: Path, dev: torch.device, dtype: torch.dtype | None = None):
    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    sd = ckpt["model"]
    hidden = sd["encoder.0.weight"].shape[0]
    obs_dim = sd["encoder.0.weight"].shape[1]
    gru_dim = sd["actor.weight"].shape[1]
    use_v3 = ("zone_query.weight" in sd) or (obs_dim >= V3_OBS_DIM)
    dt = _eval_dtype(dev) if dtype is None else dtype
    pol = build_policy(obs_dim, 63, hidden=hidden, gru_dim=gru_dim, use_v3=use_v3)
    pol.load_state_dict(sd)
    pol = pol.to(device=dev, dtype=dt).eval()
    if dev.type == "cuda":
        pol.gru.flatten_parameters()
    return pol, obs_dim, use_v3


def ckpt_update(path: Path) -> int:
    c = torch.load(str(path), map_location="cpu", weights_only=False)
    return int(c.get("update", 0))


def _prep_eval_map_table(env, dev: torch.device, dt: torch.dtype, *pols):
    if dev.type == "cuda" and hasattr(env, "map_zone_table"):
        mz = torch.from_numpy(np.asarray(env.map_zone_table(), dtype=np.float32)).to(device=dev, dtype=dt)
        for p in pols:
            p.refresh_zone_key_cache(mz)
        return True
    for p in pols:
        p.refresh_zone_key_cache(None)
    return False


@torch.no_grad()
def eval_vs_bot(
    pol,
    mode: int,
    dev: torch.device,
    s2r: torch.Tensor,
    map_paths: list[str] | None,
    num_synth: int = 0,
    n: int = 48,
) -> tuple[float, float]:
    env = btdb_env.VecOffsideEnv(
        "data",
        n,
        5,
        20000,
        mode,
        0.0,
        False,
        map_paths,
        num_synth,
        True,
        False,
    )
    dt = pol.actor.weight.dtype
    s2r_dt = s2r if s2r.dtype == dt else s2r.to(dt)
    use_map_ids = _prep_eval_map_table(env, dev, dt, pol)
    use_bf16_io = (dt == torch.bfloat16) and hasattr(env, "step_into_bf16") and hasattr(env, "reset_into_bf16")
    hx = pol.init_hidden(n, dev, dtype=dt)
    dm = np.zeros(n, dtype=np.bool_)
    w = np.zeros(n, dtype=np.float32)
    r = np.zeros(n, dtype=np.int32)
    if use_bf16_io:
        h_o0 = torch.empty((n, env.obs_dim), dtype=torch.uint16, pin_memory=True)
        h_m0 = torch.empty((n, env.num_actions), dtype=torch.bool, pin_memory=True)
        h_mid = torch.empty((n,), dtype=torch.int64, pin_memory=True)
        np_o0, np_m0, np_mid = h_o0.numpy(), h_m0.numpy(), h_mid.numpy()
        np_r0 = np.zeros(n, dtype=np.float32)
        np_dn = np.zeros(n, dtype=np.float32)
        np_rnd = np.zeros(n, dtype=np.int32)
        np_win = np.zeros(n, dtype=np.int32)
        env.reset_into_bf16(np_o0, np_m0, None, None, np_mid if use_map_ids else None)
        d_dn = torch.zeros((n,), dtype=torch.float32, device=dev)
        noise_buf = torch.empty((n, 192), dtype=dt, device=dev)
        for _ in range(3600):
            ot = h_o0.view(torch.bfloat16).to(dev, non_blocking=True)
            ot.mul_(s2r_dt)
            ot[:, 28:220].mul_(noise_buf.uniform_(0.85, 1.15))
            mt = h_m0.to(dev, non_blocking=True)
            mid_t = h_mid.to(dev, non_blocking=True) if use_map_ids else None
            a, hx = pol.act_only_step_inf(ot, mt, hx, d_dn, map_ids=mid_t)
            done_c = env.step_into_bf16(
                a.cpu().numpy(), None, np_o0, np_m0, np_r0, np_dn, np_rnd, np_win, None, None,
                np_mid if use_map_ids else None,
            )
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
        o0, m0, _, _ = env.reset()
        dummy = np.zeros(n, dtype=np.int64)
        for _ in range(3600):
            ot = torch.from_numpy(o0).to(device=dev, dtype=dt) * s2r_dt
            ot[:, 28:220] *= torch.empty((n, 192), device=dev, dtype=dt).uniform_(0.85, 1.15)
            a, _, _, hx = pol.act(ot, torch.from_numpy(m0).to(dev), hx, deterministic=False)
            res = env.step(a.cpu().numpy(), dummy)
            o0, m0 = res[0], res[1]
            nw = (res[6] > 0.5) & (~dm)
            if nw.any():
                for i in np.flatnonzero(nw):
                    wi = int(res[8][i])
                    w[i] = 1.0 if wi == 1 else (0.5 if wi == 0 else 0.0)
                    r[i] = int(res[7][i])
                dm |= nw
                if dm.all():
                    break
    return 100.0 * float(w.mean()), float(r.mean())


@torch.no_grad()
def eval_vs_bot_farm_audit(
    pol,
    mode: int,
    dev: torch.device,
    s2r: torch.Tensor,
    map_paths: list[str] | None,
    num_synth: int = 0,
    n: int = 24,
) -> dict[str, float]:
    """Full R1 eval vs a bot tracking WR, avgR, and DFA Farm/Jugg/Ace behavioral metrics."""
    env = btdb_env.VecOffsideEnv(
        "data", n, 5, 20000, mode, 0.0, False, map_paths, num_synth, True, False
    )
    dt = pol.actor.weight.dtype
    s2r_dt = s2r if s2r.dtype == dt else s2r.to(dt)
    use_map_ids = _prep_eval_map_table(env, dev, dt, pol)
    use_bf16_io = (dt == torch.bfloat16) and hasattr(env, "step_into_bf16") and hasattr(env, "reset_into_bf16")
    hx = pol.init_hidden(n, dev, dtype=dt)
    dm = np.zeros(n, dtype=np.bool_)
    w = np.zeros(n, dtype=np.float32)
    r = np.zeros(n, dtype=np.int32)
    place_farm = np.zeros(n, dtype=np.int32)
    upg_farm_p1 = np.zeros(n, dtype=np.int32)
    place_ace = np.zeros(n, dtype=np.int32)
    max_farms = np.zeros(n, dtype=np.int32)
    reached_jugg = np.zeros(n, dtype=np.bool_)

    if use_bf16_io:
        h_o0 = torch.empty((n, env.obs_dim), dtype=torch.uint16, pin_memory=True)
        h_m0 = torch.empty((n, env.num_actions), dtype=torch.bool, pin_memory=True)
        h_mid = torch.empty((n,), dtype=torch.int64, pin_memory=True)
        np_o0, np_m0, np_mid = h_o0.numpy(), h_m0.numpy(), h_mid.numpy()
        np_r0 = np.zeros(n, dtype=np.float32)
        np_dn = np.zeros(n, dtype=np.float32)
        np_rnd = np.zeros(n, dtype=np.int32)
        np_win = np.zeros(n, dtype=np.int32)
        env.reset_into_bf16(np_o0, np_m0, None, None, np_mid if use_map_ids else None)
        d_dn = torch.zeros((n,), dtype=torch.float32, device=dev)
        noise_buf = torch.empty((n, 192), dtype=dt, device=dev)
        for _ in range(3600):
            ot = h_o0.view(torch.bfloat16).to(dev, non_blocking=True)
            ot.mul_(s2r_dt)
            ot[:, 28:220].mul_(noise_buf.uniform_(0.85, 1.15))
            mt = h_m0.to(dev, non_blocking=True)
            mid_t = h_mid.to(dev, non_blocking=True) if use_map_ids else None
            a, hx = pol.act_only_step_inf(ot, mt, hx, d_dn, map_ids=mid_t)
            anp = a.cpu().numpy()
            active = ~dm
            for i in np.flatnonzero(active):
                ai = int(anp[i])
                if ai == 17:
                    place_farm[i] += 1
                elif ai == 24:
                    upg_farm_p1[i] += 1
                elif 18 <= ai <= 21:
                    place_ace[i] += 1
            done_c = env.step_into_bf16(
                anp, None, np_o0, np_m0, np_r0, np_dn, np_rnd, np_win, None, None,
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
                nw = (np_dn > 0.5) & active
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
        o0, m0, _, _ = env.reset()
        dummy = np.zeros(n, dtype=np.int64)
        for _ in range(3600):
            ot = torch.from_numpy(o0).to(device=dev, dtype=dt) * s2r_dt
            ot[:, 28:220] *= torch.empty((n, 192), device=dev, dtype=dt).uniform_(0.85, 1.15)
            a, _, _, hx = pol.act(ot, torch.from_numpy(m0).to(dev), hx, deterministic=False)
            anp = a.cpu().numpy()
            active = ~dm
            for i in np.flatnonzero(active):
                ai = int(anp[i])
                if ai == 17:
                    place_farm[i] += 1
                elif ai == 24:
                    upg_farm_p1[i] += 1
                elif 18 <= ai <= 21:
                    place_ace[i] += 1
            res = env.step(anp, dummy)
            o0, m0 = res[0], res[1]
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
            nw = (res[6] > 0.5) & active
            if nw.any():
                for i in np.flatnonzero(nw):
                    wi = int(res[8][i])
                    w[i] = 1.0 if wi == 1 else (0.5 if wi == 0 else 0.0)
                    r[i] = int(res[7][i])
                dm |= nw
                if dm.all():
                    break
    pgain = float(pol.ptr_gain.item()) if hasattr(pol, "ptr_gain") else 0.0
    return {
        "wr": 100.0 * float(w.mean()),
        "avg_r": float(r.mean()),
        "place_farm": float(place_farm.mean()),
        "upg_farm_p1": float(upg_farm_p1.mean()),
        "max_farms": float(max_farms.mean()),
        "jugg40_pct": 100.0 * float(reached_jugg.mean()),
        "place_ace": float(place_ace.mean()),
        "pgain": pgain,
    }


@torch.no_grad()
def eval_h2h_v3(
    a_pol,
    b_pol,
    b_obs_dim: int,
    dev: torch.device,
    s2r_a: torch.Tensor,
    s2r_b: torch.Tensor,
    map_paths: list[str] | None,
    num_synth: int = 0,
    n: int = 48,
    drill: bool = False,
) -> tuple[float, float]:
    env = btdb_env.VecOffsideEnv(
        "data",
        n,
        5,
        20000,
        0,
        0.0,
        drill,
        map_paths,
        num_synth,
        True,
        False,
    )
    dt_a = a_pol.actor.weight.dtype
    dt_b = b_pol.actor.weight.dtype
    s2r_a_dt = s2r_a if s2r_a.dtype == dt_a else s2r_a.to(dt_a)
    s2r_b_dt = s2r_b if s2r_b.dtype == dt_b else s2r_b.to(dt_b)
    use_map_ids = _prep_eval_map_table(env, dev, dt_a, a_pol)
    if b_obs_dim >= V3_OBS_DIM and dev.type == "cuda" and hasattr(env, "map_zone_table"):
        mz_b = torch.from_numpy(np.asarray(env.map_zone_table(), dtype=np.float32)).to(device=dev, dtype=dt_b)
        b_pol.refresh_zone_key_cache(mz_b)
    else:
        b_pol.refresh_zone_key_cache(None)
    use_bf16_io = (
        (dt_a == torch.bfloat16)
        and (dt_b == torch.bfloat16)
        and hasattr(env, "step_into_bf16")
        and hasattr(env, "reset_into_bf16")
    )
    h0 = a_pol.init_hidden(n, dev, dtype=dt_a)
    h1 = b_pol.init_hidden(n, dev, dtype=dt_b)
    dm = np.zeros(n, dtype=np.bool_)
    w = np.zeros(n, dtype=np.float32)
    r = np.zeros(n, dtype=np.int32)
    if use_bf16_io:
        h_o0 = torch.empty((n, env.obs_dim), dtype=torch.uint16, pin_memory=True)
        h_m0 = torch.empty((n, env.num_actions), dtype=torch.bool, pin_memory=True)
        h_o1 = torch.empty((n, b_obs_dim), dtype=torch.uint16, pin_memory=True)
        h_m1 = torch.empty((n, env.num_actions), dtype=torch.bool, pin_memory=True)
        h_mid = torch.empty((n,), dtype=torch.int64, pin_memory=True)
        np_o0, np_m0, np_o1, np_m1, np_mid = h_o0.numpy(), h_m0.numpy(), h_o1.numpy(), h_m1.numpy(), h_mid.numpy()
        np_r0 = np.zeros(n, dtype=np.float32)
        np_dn = np.zeros(n, dtype=np.float32)
        np_rnd = np.zeros(n, dtype=np.int32)
        np_win = np.zeros(n, dtype=np.int32)
        env.reset_into_bf16(np_o0, np_m0, np_o1, np_m1, np_mid if use_map_ids else None)
        d_dn = torch.zeros((n,), dtype=torch.float32, device=dev)
        n0_buf = torch.empty((n, 192), dtype=dt_a, device=dev)
        n1_buf = torch.empty((n, 192), dtype=dt_b, device=dev)
        b_use_mid = use_map_ids and (b_obs_dim >= V3_OBS_DIM)
        for _ in range(3600):
            ot0 = h_o0.view(torch.bfloat16).to(dev, non_blocking=True)
            ot0.mul_(s2r_a_dt)
            ot0[:, 28:220].mul_(n0_buf.uniform_(0.85, 1.15))
            ot1 = h_o1.view(torch.bfloat16).to(dev, non_blocking=True)
            ot1.mul_(s2r_b_dt)
            ot1[:, 28:220].mul_(n1_buf.uniform_(0.85, 1.15))
            mt0 = h_m0.to(dev, non_blocking=True)
            mt1 = h_m1.to(dev, non_blocking=True)
            mid_t = h_mid.to(dev, non_blocking=True) if use_map_ids else None
            a0, h0 = a_pol.act_only_step_inf(ot0, mt0, h0, d_dn, map_ids=mid_t)
            a1, h1 = b_pol.act_only_step_inf(ot1, mt1, h1, d_dn, map_ids=(mid_t if b_use_mid else None))
            done_c = env.step_into_bf16(
                a0.cpu().numpy(), a1.cpu().numpy(), np_o0, np_m0, np_r0, np_dn, np_rnd, np_win,
                np_o1, np_m1, np_mid if use_map_ids else None,
            )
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
        for _ in range(3600):
            ot0 = torch.from_numpy(o0).to(device=dev, dtype=dt_a) * s2r_a_dt
            ot0[:, 28:220] *= torch.empty((n, 192), device=dev, dtype=dt_a).uniform_(0.85, 1.15)
            o1_in = o1[:, :b_obs_dim] if o1.shape[1] > b_obs_dim else o1
            ot1 = torch.from_numpy(o1_in).to(device=dev, dtype=dt_b) * s2r_b_dt
            ot1[:, 28:220] *= torch.empty((n, 192), device=dev, dtype=dt_b).uniform_(0.85, 1.15)

            a0, _, _, h0 = a_pol.act(ot0, torch.from_numpy(m0).to(dev), h0, deterministic=False)
            a1, _, _, h1 = b_pol.act(ot1, torch.from_numpy(m1).to(dev), h1, deterministic=False)
            res = env.step(a0.cpu().numpy(), a1.cpu().numpy())
            o0, m0, o1, m1 = res[0], res[1], res[2], res[3]
            nw = (res[6] > 0.5) & (~dm)
            if nw.any():
                for i in np.flatnonzero(nw):
                    wi = int(res[8][i])
                    w[i] = 1.0 if wi == 1 else (0.5 if wi == 0 else 0.0)
                    r[i] = int(res[7][i])
                dm |= nw
                if dm.all():
                    break
    return 100.0 * float(w.mean()), float(r.mean())


def run_train(cmd_args: list[str], label: str) -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    env["PYTHONUNBUFFERED"] = "1"
    log(f"Launching {label}: {' '.join(cmd_args)}")
    p = subprocess.run([PYTHON, "-u", str(ROOT / "rl" / "train_ppo.py")] + cmd_args, cwd=str(ROOT), env=env)
    if p.returncode != 0:
        raise RuntimeError(f"{label} failed with exit code {p.returncode}")


META_BOT_BENCH = (
    (6, "NFI"),
    (7, "TFW"),
    (8, "BFW"),
    (9, "NFM"),
    (11, "CBM"),
    (12, "HFI"),
    (13, "BFS"),
    (14, "NIV"),
    (15, "HIV"),
)

PINNED_ANCHOR_CYCLES = (2, 3, 7)
FIXED_V3_ANCHORS = ("v3_multimap_c3.pt", "v3_multimap_c7.pt")
FIXED_V2_ANCHORS = ("v2_boosts_768_c25.pt", "v2_boosts_768_c13.pt")


def _snap_sort_key(path: Path) -> tuple[int, float]:
    m = re.search(r"_u(\d+)", path.stem)
    if m:
        return (int(m.group(1)), path.stat().st_mtime)
    mc = re.search(r"_c(\d+)", path.stem)
    if mc:
        return (int(mc.group(1)), path.stat().st_mtime)
    return (0, path.stat().st_mtime)


def next_archive_cycle(archive_dir: Path, archive_prefix: str = "v3_multimap") -> int:
    max_c = 0
    pat = re.compile(rf"{re.escape(archive_prefix)}_c(\d+)")
    for p in archive_dir.glob(f"{archive_prefix}_c*.pt"):
        m = pat.fullmatch(p.stem)
        if m:
            max_c = max(max_c, int(m.group(1)))
    return max_c + 1


def ensure_pinned_anchors(
    ckpt_dir: Path,
    archive_dir: Path,
    archive_prefix: str = "v3_multimap",
    seed_ckpt: Path | None = None,
    pin_seed_anchor: bool = False,
) -> list[Path]:
    pinned: list[Path] = []
    if pin_seed_anchor and seed_ckpt is not None and seed_ckpt.exists():
        dst = ckpt_dir / f"league_anchor_{seed_ckpt.stem}.pt"
        if not dst.exists():
            shutil.copy2(seed_ckpt, dst)
            log(f"Pinned BC/seed Farm anchor {seed_ckpt.name} -> {dst.name}")
        pinned.append(dst)
    if archive_prefix == "v3_multimap":
        for k in PINNED_ANCHOR_CYCLES:
            src = archive_dir / f"v3_multimap_c{k}.pt"
            dst = ckpt_dir / f"league_anchor_c{k}.pt"
            if src.exists():
                if not dst.exists():
                    shutil.copy2(src, dst)
                    log(f"Pinned historical anchor {src.name} -> {dst.name}")
                pinned.append(dst)
    return pinned


def build_scout_pool(
    ckpt_dir: Path,
    archive_dir: Path,
    max_recent_snaps: int = 6,
    archive_prefix: str = "v3_multimap",
) -> list[Path]:
    """
    Build a diverse, non-alphabetical scouting pool combining:
      1. Pinned historical champions (league_anchor_*.pt; plus archive c2/c3/c4/c7 for legacy v3_multimap),
      2. ALL admitted exploiters (league_exploiter_*.pt, newest first),
      3. Most recent league_gru_*.pt snapshots sorted by numeric update / mtime.
    """
    chosen: list[Path] = []
    seen: set[Path] = set()

    def _add(p: Path) -> None:
        if not p.exists():
            return
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            chosen.append(p)

    # 1. Pinned historical anchors (+ legacy milestone champions only for v3_multimap)
    for p in sorted(ckpt_dir.glob("league_anchor_*.pt"), key=_snap_sort_key):
        _add(p)
    if archive_prefix == "v3_multimap":
        for k in (2, 3, 4, 7):
            anchor_in_dir = ckpt_dir / f"league_anchor_c{k}.pt"
            if not anchor_in_dir.exists():
                _add(archive_dir / f"v3_multimap_c{k}.pt")

    # 2. ALL admitted exploiters (newest first)
    exps = sorted(ckpt_dir.glob("league_exploiter_*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    for p in exps:
        _add(p)

    # 3. Most recent league_gru snapshots by numeric update (NEVER alphabetical!)
    snaps = sorted(ckpt_dir.glob("league_gru_*.pt"), key=_snap_sort_key)
    for p in snaps[-max_recent_snaps:]:
        _add(p)
    return chosen


def parse_deadline(until_str: str) -> float | None:
    if not until_str:
        return None
    now = datetime.now()
    hh, mm = [int(x) for x in until_str.split(":")]
    target = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    if target.timestamp() <= now.timestamp():
        target = target + timedelta(days=1)
    return target.timestamp()


def benchmark_policy(
    pol,
    dev: torch.device,
    s2r_v3: torch.Tensor,
    s2r_v2: torch.Tensor,
    map_paths: list[str] | None,
    num_synth: int,
    eval_games: int,
    multi_loadout: bool,
    v3_anchor_names: tuple[str, ...] = FIXED_V3_ANCHORS,
) -> dict[str, object]:
    v3_r1: list[str] = []
    v3_drill: list[str] = []
    for v3_name in v3_anchor_names:
        v3_p = ARCHIVE_DIR / v3_name
        if v3_p.exists():
            v3_pol, v3_dim, _ = load_any_policy(v3_p, dev)
            wr_r1, r_r1 = eval_h2h_v3(
                pol, v3_pol, v3_dim, dev, s2r_v3, s2r_v3, map_paths, min(8, num_synth), n=eval_games, drill=False
            )
            wr_dr, r_dr = eval_h2h_v3(
                pol, v3_pol, v3_dim, dev, s2r_v3, s2r_v3, map_paths, min(8, num_synth), n=eval_games, drill=True
            )
            v3_r1.append(f"{v3_name}: {wr_r1:.1f}% (R{r_r1:.1f})")
            v3_drill.append(f"{v3_name}: {wr_dr:.1f}% (R{r_dr:.1f})")
            del v3_pol

    v2_r1: list[str] = []
    v2_drill: list[str] = []
    for v2_name in FIXED_V2_ANCHORS:
        v2_p = ARCHIVE_DIR / v2_name
        if v2_p.exists():
            v2_pol, v2_dim, _ = load_any_policy(v2_p, dev)
            wr_v2, r_v2 = eval_h2h_v3(
                pol, v2_pol, v2_dim, dev, s2r_v3, s2r_v2, None, 0, n=eval_games, drill=False
            )
            wr_v2_dr, r_v2_dr = eval_h2h_v3(
                pol, v2_pol, v2_dim, dev, s2r_v3, s2r_v2, None, 0, n=eval_games, drill=True
            )
            v2_r1.append(f"{v2_name}: {wr_v2:.1f}% (R{r_v2:.1f})")
            v2_drill.append(f"{v2_name}: {wr_v2_dr:.1f}% (R{r_v2_dr:.1f})")
            del v2_pol

    pf_audit = eval_vs_bot_farm_audit(pol, 5, dev, s2r_v3, map_paths, 0, n=24)

    meta_lines: list[str] = []
    if multi_loadout:
        for m_mode, m_name in META_BOT_BENCH:
            wr_m, r_m = eval_vs_bot(pol, m_mode, dev, s2r_v3, map_paths, min(4, num_synth), n=24)
            meta_lines.append(f"{m_name}:{wr_m:.0f}%(R{r_m:.1f})")
    return {
        "v3_r1": v3_r1,
        "v3_drill": v3_drill,
        "v2_r1": v2_r1,
        "v2_drill": v2_drill,
        "meta_bots": meta_lines,
        "profarm_audit": pf_audit,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="v3 Multi-Map + Multi-Loadout League Orchestrator")
    ap.add_argument("--ckpt-dir", type=str, default="checkpoints_v3_multimap")
    ap.add_argument("--log-md", type=str, default="logs/v3_multimap_log.md")
    ap.add_argument("--archive-prefix", type=str, default="v3_multimap")
    ap.add_argument("--seed-ckpt", type=str, default="checkpoints_archive/v3_pretrain_synth.pt")
    ap.add_argument("--pin-seed-anchor", action="store_true", help="Pin --seed-ckpt permanently into PFSP pool & benchmark anchors")
    ap.add_argument("--skip-exploiters-first", action="store_true", help="Skip exploiters on the first cycle (ideal for BC->RL handoff Cycle 1)")
    ap.add_argument("--skip-exploiters", action="store_true", help="Skip exploiters on all cycles in this run (straight Main League progression)")
    ap.add_argument("--maps", type=str, default="data/maps", help="Comma-separated map .toml paths or directory")
    ap.add_argument("--synthetic-maps", type=int, default=2)
    ap.add_argument("--multi-loadout", action="store_true", help="Include all 9 Phase-2 meta bots (incl. Eco NIV & HIV) in league")
    ap.add_argument("--num-envs", type=int, default=3072)
    ap.add_argument("--num-minibatches", type=int, default=8)
    ap.add_argument("--rollout-steps", type=int, default=128)
    ap.add_argument("--ppo-epochs", type=int, default=1, help="PPO epochs per rollout update (1 recommended for high-throughput large-batch PPO)")
    ap.add_argument("--exploit-num-envs", type=int, default=0, help="Override --num-envs for Exploiters (0 = use --num-envs)")
    ap.add_argument("--exploit-num-minibatches", type=int, default=0, help="Override --num-minibatches for Exploiters (0 = use --num-minibatches)")
    ap.add_argument("--async-ppo", action="store_true", default=True, help="Enable 1-update async pipelined Packed-E2E PPO overlap on CUDA (default: on, auto-falls back if VRAM tight)")
    ap.add_argument("--no-async-ppo", action="store_false", dest="async_ppo", help="Disable async PPO overlap and use strictly synchronous shared-buffer PPO")
    ap.add_argument("--main-lr", type=float, default=1.0e-4)
    ap.add_argument("--main-warmup", type=int, default=25, help="LR warmup updates on first cycle (subsequent cycles use min(25, main_warmup))")
    ap.add_argument("--main-critic-warmup", type=int, default=15, help="Critic-only warmup updates on first cycle when starting from BC (0 = off)")
    ap.add_argument("--main-vf-coef", type=float, default=0.15, help="Value loss coefficient (0.15 balances +/-10 terminal rewards with unit-var advantages)")
    ap.add_argument("--main-target-kl", type=float, default=0.015)
    ap.add_argument("--main-ent", type=float, default=0.0003)
    ap.add_argument("--main-ent-end", type=float, default=0.0001)
    ap.add_argument("--exploit-updates", type=int, default=1500, help="~390M-step multi-horizon exploiter budget (with 90%x2 early stop)")
    ap.add_argument("--main-updates", type=int, default=2800, help="~700M-step main PFSP dual-selfplay cycle")
    ap.add_argument("--cycles", type=int, default=6)
    ap.add_argument("--start-cycle", type=int, default=0, help="First cycle number (0 = auto-detect max archived v3_multimap_cN + 1)")
    ap.add_argument("--v2-exploiter-target", type=str, default="", help="Optional cross-arch v2 checkpoint (e.g. checkpoints_archive/v2_boosts_768_c13.pt) to exploit & admit into PFSP")
    ap.add_argument("--v2-exploiter-every", type=int, default=0, help="Run cross-arch v2 exploiter every N cycles when --v2-exploiter-target is set (0 = disabled)")
    ap.add_argument("--only-v2-exploiter-first", action="store_true", help="On the first cycle only, skip scouting + 3 v3 exploiters and run only the cross-arch v2 exploiter before Main League")
    ap.add_argument("--farm-exploiter-seed", type=str, default="", help="Optional Farm+Jugg macro exploiter seed (e.g. checkpoints_archive/v3_cal3_stage1.pt) trained on pure R1 vs champion")
    ap.add_argument("--farm-exploiter-bc-kl-ckpt", type=str, default="", help="Optional decaying BC-KL anchor for the Farm+Jugg exploiter only (anneals to 0.0)")
    ap.add_argument("--farm-exploiter-bc-kl", type=float, default=0.008, help="Initial BC-KL coef for Farm+Jugg exploiter (linearly annealed to 0.0)")
    ap.add_argument("--farm-exploiter-updates", type=int, default=1000, help="Update budget for Farm+Jugg exploiter (with 90%x2 early stop)")
    ap.add_argument("--until", type=str, default="", help="Optional local wall-clock stop time HH:MM")
    ap.add_argument("--eval-games", type=int, default=48)
    ap.add_argument("--stage2-first", action="store_true", help="Run Stage 2 multi-loadout pretrain to --stage2-total-updates, archive, then chain into Stage 3 cycles")
    ap.add_argument("--stage2-ckpt-dir", type=str, default="checkpoints_v3_stage2")
    ap.add_argument("--stage2-seed", type=str, default="checkpoints_archive/v3_pretrain_synth.pt")
    ap.add_argument("--stage2-total-updates", type=int, default=9500)
    ap.add_argument("--stage2-archive", type=str, default="checkpoints_archive/v3_stage2_multiloadout.pt")
    ap.add_argument("--stage2-synthetic-maps", type=int, default=2)
    ap.add_argument("--hard-bot-stage1-first", action="store_true", help="Run Stage-1 Hard-Bot (mode=16) + decaying AlphaStar BC-KL anchor before Zero-KL Self-Play League Cycles")
    ap.add_argument("--stage1-ckpt-dir", type=str, default="checkpoints_v3_bc_stage1")
    ap.add_argument("--stage1-archive", type=str, default="checkpoints_archive/v3_bc_stage1.pt")
    ap.add_argument("--stage1-updates", type=int, default=1000)
    ap.add_argument("--stage1-bc-kl", type=float, default=0.015)
    ap.add_argument("--stage1-bc-kl-end", type=float, default=0.002)
    ap.add_argument("--stage1-only", action="store_true", help="Stop cleanly after Stage-1 Hard-Bot + BC-KL audit (skip Stage-3 league cycles)")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eval_dt = _eval_dtype(dev)
    s2r_v3 = build_sim2real_obs_mask(V3_OBS_DIM, dev, eval_dt)
    s2r_v2 = build_sim2real_obs_mask(796, dev, eval_dt)

    ckpt_dir = ROOT / args.ckpt_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    log_md = ROOT / args.log_md
    log_md.parent.mkdir(parents=True, exist_ok=True)
    arch_prefix = args.archive_prefix
    seed_path = ROOT / args.seed_ckpt

    map_paths = _resolve_map_paths(args.maps)
    deadline = parse_deadline(args.until)

    # Optional Stage 2 -> Stage 3 unattended overnight chain!
    if args.stage2_first:
        s2_dir = ROOT / args.stage2_ckpt_dir
        s2_dir.mkdir(parents=True, exist_ok=True)
        s2_latest = s2_dir / "latest_gru.pt"
        s2_arch = ROOT / args.stage2_archive
        s2_seed = ROOT / args.stage2_seed
        s2_target = int(args.stage2_total_updates)

        arch_done = s2_arch.exists() and ckpt_update(s2_arch) >= s2_target
        if arch_done:
            log(f"Stage 2 archive already complete: {s2_arch} (upd={ckpt_update(s2_arch)} >= {s2_target}); chaining straight to Stage 3.")
        else:
            if s2_latest.exists():
                s2_resume = s2_latest
                cur_s2_upd = ckpt_update(s2_latest)
            else:
                if not s2_seed.exists():
                    raise FileNotFoundError(f"Stage 2 seed checkpoint not found: {s2_seed}")
                s2_resume = s2_seed
                cur_s2_upd = ckpt_update(s2_seed)
                init_league = s2_dir / f"league_gru_u{cur_s2_upd:05d}.pt"
                if not init_league.exists():
                    shutil.copy2(s2_seed, init_league)

            if cur_s2_upd < s2_target:
                log(
                    f"================ STAGE 2 PRETRAIN (upd {cur_s2_upd} -> {s2_target}) "
                    f"| real_maps={len(map_paths or [])} + synth={args.stage2_synthetic_maps} ================"
                )
                s2_args = [
                    "--v3",
                    "--maps", args.maps,
                    "--synthetic-maps", str(args.stage2_synthetic_maps),
                    "--sim2real",
                    "--num-envs", str(args.num_envs),
                    "--num-minibatches", str(args.num_minibatches),
                    "--ppo-epochs", str(args.ppo_epochs),
                    "--pipeline",
                    "--dual-selfplay",
                    "--hidden", "768", "--gru-dim", "512",
                    "--lr", "2.5e-4",
                    "--ent-coef", "0.004", "--ent-coef-end", "0.0008",
                    "--curriculum-updates", "0",
                    "--total-updates", str(s2_target),
                    "--resume", str(s2_resume),
                    "--save-every", "250",
                    "--league-save-every", "500",
                    "--log-every", "50",
                    "--ckpt-dir", str(s2_dir),
                    "--eval-replay", "replays/v3_stage2_eval.json",
                    "--run-name", "v3_stage2_multiloadout",
                ]
                if args.multi_loadout:
                    s2_args.append("--multi-loadout")
                if args.async_ppo:
                    s2_args.append("--async-ppo")
                # Use fresh cosine schedule when starting from Stage-1 / early Stage-2 (<=850); preserve schedule on mid-run resume
                if cur_s2_upd <= 850:
                    s2_args.append("--fresh-schedule")
                run_train(s2_args, "Stage 2 Multi-Map Multi-Loadout Pretrain")

            if not s2_latest.exists():
                raise FileNotFoundError(f"Expected Stage 2 checkpoint missing after run: {s2_latest}")
            shutil.copy2(s2_latest, s2_arch)
            s2_done_upd = ckpt_update(s2_arch)
            log(f"Archived Stage 2 champion -> {s2_arch} (upd={s2_done_upd})")

            s2_pol, _, _ = load_any_policy(s2_arch, dev)
            s2_bench = benchmark_policy(
                s2_pol, dev, s2r_v3, s2r_v2, map_paths, args.synthetic_maps, args.eval_games, args.multi_loadout
            )
            del s2_pol
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            s2_summary = (
                f"## Stage 2 Complete ({datetime.now().strftime('%Y-%m-%d %H:%M')}) — `{s2_arch.name}` (upd={s2_done_upd})\n"
                f"- Maps: {len(map_paths or [])} calibrated real + {args.stage2_synthetic_maps} synthetic\n"
                f"- Full R1 H2H vs Offside v2 Anchors: {', '.join(s2_bench['v2_r1']) if s2_bench['v2_r1'] else 'n/a'}\n"
                f"- Macro Drill H2H (R13/R17/R22) vs Offside v2 Anchors: {', '.join(s2_bench['v2_drill']) if s2_bench['v2_drill'] else 'n/a'}\n"
                + (f"- Phase-2 Meta Bots (all 9): {', '.join(s2_bench['meta_bots'])}\n" if s2_bench["meta_bots"] else "")
                + "\n"
            )
            with log_md.open("a", encoding="utf-8") as f:
                f.write(s2_summary)
            log(s2_summary.strip())

        # Seed Stage 3 directory from Stage 2 archive + Stage 2 historical league pool!
        latest = ckpt_dir / "latest_gru.pt"
        if (not latest.exists()) or ckpt_update(latest) < ckpt_update(s2_arch):
            shutil.copy2(s2_arch, latest)
            s2_upd = ckpt_update(s2_arch)
            shutil.copy2(s2_arch, ckpt_dir / f"league_gru_u{s2_upd:05d}.pt")
            for lp in sorted(s2_dir.glob("league_gru_*.pt")):
                dst_lp = ckpt_dir / lp.name
                if not dst_lp.exists():
                    shutil.copy2(lp, dst_lp)
            log(f"Seeded Stage 3 {ckpt_dir} from {s2_arch} + {len(list(ckpt_dir.glob('league_gru_*.pt')))} league snapshots")

    # Optional Stage-1 Hard-Bot (mode=16) + Decaying AlphaStar BC-KL Anchor -> Pure Zero-KL League Chain!
    s1_extra_anchors: list[str] = []
    if args.hard_bot_stage1_first:
        s1_dir = ROOT / args.stage1_ckpt_dir
        s1_dir.mkdir(parents=True, exist_ok=True)
        s1_latest = s1_dir / "latest_gru.pt"
        s1_arch = ROOT / args.stage1_archive
        s1_target = int(args.stage1_updates)
        if not seed_path.exists():
            raise FileNotFoundError(f"Stage 1 BC seed checkpoint not found: {seed_path}")

        s1_done = s1_arch.exists() and ckpt_update(s1_arch) >= s1_target
        if s1_done:
            log(f"Stage 1 Hard-Bot + BC-KL archive already complete: {s1_arch} (upd={ckpt_update(s1_arch)} >= {s1_target}); chaining straight to Zero-KL League.")
        else:
            # Pin BC seed in Stage 1 PFSP pool so the 25% PFSP slot plays against the authentic Farm warmstart + Stage-1 snapshots
            s1_anchor = s1_dir / f"league_anchor_{seed_path.name}"
            if not s1_anchor.exists():
                shutil.copy2(seed_path, s1_anchor)
            s1_resume = s1_latest if s1_latest.exists() else seed_path
            cur_s1_upd = ckpt_update(s1_resume)
            if cur_s1_upd < s1_target:
                s1_args = [
                    "--v3",
                    "--hard-bot-stage1",
                    "--maps", args.maps,
                    "--synthetic-maps", str(args.synthetic_maps),
                    "--sim2real",
                    "--num-envs", str(args.num_envs),
                    "--num-minibatches", str(args.num_minibatches),
                    "--rollout-steps", str(args.rollout_steps),
                    "--ppo-epochs", str(args.ppo_epochs),
                    "--pipeline",
                    "--dual-selfplay",
                    "--shaping-start", "0.0", "--shaping-end", "0.0",
                    "--hidden", "768", "--gru-dim", "512",
                    "--lr", str(args.main_lr),
                    "--lr-warmup-updates", str(args.main_warmup),
                    "--critic-warmup-updates", str(args.main_critic_warmup if cur_s1_upd == 0 else 0),
                    "--vf-coef", str(args.main_vf_coef),
                    "--target-kl", str(args.main_target_kl),
                    "--ent-coef", str(args.main_ent), "--ent-coef-end", str(args.main_ent_end),
                    "--bc-kl-ckpt", str(seed_path),
                    "--bc-kl-coef", str(args.stage1_bc_kl),
                    "--bc-kl-coef-end", str(args.stage1_bc_kl_end),
                    "--curriculum-updates", "0",
                    "--total-updates", str(s1_target),
                    "--fresh-schedule",
                    "--resume", str(s1_resume),
                    "--save-every", "250",
                    "--league-save-every", "333",
                    "--log-every", "50",
                    "--ckpt-dir", str(s1_dir),
                    "--eval-replay", f"replays/{s1_arch.stem}.json",
                    "--run-name", f"{arch_prefix}_stage1_hardbot_bckl",
                ]
                if args.async_ppo:
                    s1_args.append("--async-ppo")
                else:
                    s1_args.append("--no-async-ppo")
                run_train(
                    s1_args,
                    f"Stage 1 Hard-Bot + BC-KL ({cur_s1_upd} -> {s1_target}, kl={args.stage1_bc_kl}->{args.stage1_bc_kl_end})",
                )
            if not s1_latest.exists():
                raise FileNotFoundError(f"Expected Stage 1 checkpoint missing after run: {s1_latest}")
            shutil.copy2(s1_latest, s1_arch)
            s1_done_upd = ckpt_update(s1_arch)
            log(f"Archived Stage 1 Hard-Bot + BC-KL champion -> {s1_arch} (upd={s1_done_upd})")

            s1_pol, _, _ = load_any_policy(s1_arch, dev)
            s1_bench = benchmark_policy(
                s1_pol, dev, s2r_v3, s2r_v2, map_paths, args.synthetic_maps, args.eval_games, True,
                v3_anchor_names=(seed_path.name,),
            )
            del s1_pol
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            pf1 = s1_bench["profarm_audit"]
            s1_summary = (
                f"## Stage 1 Hard-Bot + BC-KL Complete ({datetime.now().strftime('%Y-%m-%d %H:%M')}) — `{s1_arch.name}` (upd={s1_done_upd})\n"
                f"- Config: mode=16 (50% Hard Bots ProFarm+NFI+NFM+NIV + 25% Dual-SP + 25% PFSP), BC-KL {args.stage1_bc_kl}->{args.stage1_bc_kl_end} to `{seed_path.name}`\n"
                f"- vs ProFarmBot (12 maps): **{pf1['wr']:.1f}%** (R{pf1['avg_r']:.1f}) | "
                f"maxFarms={pf1['max_farms']:.2f} PlaceFarm={pf1['place_farm']:.2f} UpgFarmP1={pf1['upg_farm_p1']:.2f} "
                f"Jugg40={pf1['jugg40_pct']:.0f}% PlaceAce={pf1['place_ace']:.2f} pgain={pf1['pgain']:.2f}\n"
                f"- Full R1 H2H vs Fixed v3 Anchors: {', '.join(s1_bench['v3_r1']) if s1_bench['v3_r1'] else 'n/a'}\n"
                f"- Full R1 H2H vs Offside v2 Anchors: {', '.join(s1_bench['v2_r1']) if s1_bench['v2_r1'] else 'n/a'}\n"
                f"- Macro Drill H2H (R13/R17/R22) vs Fixed v3 Anchors: {', '.join(s1_bench['v3_drill']) if s1_bench['v3_drill'] else 'n/a'}\n"
                f"- Macro Drill H2H (R13/R17/R22) vs Offside v2 Anchors: {', '.join(s1_bench['v2_drill']) if s1_bench['v2_drill'] else 'n/a'}\n"
                + (f"- Phase-2 Meta Bots (all 9): {', '.join(s1_bench['meta_bots'])}\n" if s1_bench["meta_bots"] else "")
                + "\n"
            )
            with log_md.open("a", encoding="utf-8") as f:
                f.write(s1_summary)
            log(s1_summary.strip())

        if args.stage1_only:
            log("--stage1-only set; exiting cleanly after Stage 1 Hard-Bot + BC-KL audit.")
            return

        # Seed Pure Zero-KL League directory from Stage 1 champion + pin BOTH v3_bc_stage1.pt & v3_bc_farm_warmstart.pt!
        latest = ckpt_dir / "latest_gru.pt"
        if (not latest.exists()) or ckpt_update(latest) < ckpt_update(s1_arch):
            shutil.copy2(s1_arch, latest)
            shutil.copy2(s1_arch, ckpt_dir / f"league_gru_u{ckpt_update(s1_arch):05d}.pt")
            log(f"Seeded Zero-KL League {ckpt_dir} from {s1_arch}")
        s1_pin = ckpt_dir / f"league_anchor_{s1_arch.name}"
        if not s1_pin.exists():
            shutil.copy2(s1_arch, s1_pin)
            log(f"Pinned Stage-1 Farm anchor {s1_arch.name} -> {s1_pin.name}")
        s1_extra_anchors.append(s1_arch.name)

    latest = ckpt_dir / "latest_gru.pt"
    if not latest.exists():
        seed = ROOT / args.seed_ckpt
        if not seed.exists():
            raise FileNotFoundError(f"Seed checkpoint not found: {seed}")
        shutil.copy2(seed, latest)
        shutil.copy2(seed, ckpt_dir / f"league_gru_u{ckpt_update(seed):05d}.pt")
        log(f"Seeded {latest} from {seed}")

    exp_num_envs = args.exploit_num_envs if args.exploit_num_envs > 0 else args.num_envs
    exp_num_mbs = args.exploit_num_minibatches if args.exploit_num_minibatches > 0 else args.num_minibatches
    pinned_anchors = ensure_pinned_anchors(
        ckpt_dir, ARCHIVE_DIR, archive_prefix=arch_prefix, seed_ckpt=seed_path, pin_seed_anchor=args.pin_seed_anchor
    )
    start_cyc = args.start_cycle if args.start_cycle > 0 else next_archive_cycle(ARCHIVE_DIR, archive_prefix=arch_prefix)
    end_cyc = start_cyc + args.cycles - 1
    v3_anchor_names = (
        tuple(dict.fromkeys([seed_path.name, *s1_extra_anchors]))
        if (args.pin_seed_anchor and arch_prefix != "v3_multimap")
        else FIXED_V3_ANCHORS
    )

    log(
        f"v3 Multi-Map Stage 3 Orchestrator ready | prefix={arch_prefix} | cycles={start_cyc}..{end_cyc} | "
        f"real_maps={len(map_paths or [])} | synth={args.synthetic_maps} | multi_loadout={args.multi_loadout} | "
        f"main={args.num_envs}env/mb{args.num_minibatches}/ep{args.ppo_epochs}x{args.main_updates} | "
        f"exploit={exp_num_envs}env/mb{exp_num_mbs}/ep{args.ppo_epochs}x{args.exploit_updates} | async_ppo={args.async_ppo} | "
        f"pinned_anchors={[p.name for p in pinned_anchors]}"
    )

    for cyc in range(start_cyc, end_cyc + 1):
        if deadline is not None and time.time() >= deadline:
            log(f"Reached --until {args.until}; stopping cleanly before Cycle {cyc}.")
            break

        log(f"================ CYCLE {cyc} (run {cyc - start_cyc + 1}/{args.cycles}) ================")
        base_upd = ckpt_update(latest)
        macro_is_farm = False

        if args.skip_exploiters or (args.skip_exploiters_first and cyc == start_cyc):
            exp_specs: list[tuple[str, Path, Path, bool, str, str]] = []
            log(f"  --skip-exploiters active on Cycle {cyc}: launching Main League straight from {latest.name}")
        elif args.only_v2_exploiter_first and cyc == start_cyc:
            exp_specs = []
            if args.v2_exploiter_target:
                v2_target_p = ROOT / args.v2_exploiter_target
                if v2_target_p.exists():
                    exp_specs.append((f"v2_{v2_target_p.stem[-3:]}", latest, v2_target_p, True, "0.0003", "0.0001"))
            log(f"  --only-v2-exploiter-first active on Cycle {cyc}: skipping scout & v3 exploiters, running {[s[0] for s in exp_specs]}")
        else:
            champ_pol, _, _ = load_any_policy(latest, dev)
            # 1. Diverse non-alphabetical scout across pinned anchors, ALL exploiters, and recent snapshots
            scout_pool = build_scout_pool(ckpt_dir, ARCHIVE_DIR, max_recent_snaps=6, archive_prefix=arch_prefix)
            log(f"  Scouting {len(scout_pool)} diverse opponents (anchors + exploiters + recent numeric snaps)")
            scores: list[tuple[float, Path]] = []
            for opp_p in scout_pool:
                try:
                    opp_pol, opp_dim, _ = load_any_policy(opp_p, dev)
                    s2r_opp = s2r_v3 if opp_dim >= V3_OBS_DIM else s2r_v2
                    wr, avgr = eval_h2h_v3(
                        champ_pol, opp_pol, opp_dim, dev, s2r_v3, s2r_opp, map_paths, min(8, args.synthetic_maps), n=args.eval_games, drill=False
                    )
                    scores.append((wr, opp_p))
                    log(f"  Scout vs {opp_p.name}: WR={wr:.1f}% avgR={avgr:.1f}")
                    del opp_pol
                except Exception as exc:
                    log(f"  Skip scout {opp_p.name}: {exc}")
            scores.sort(key=lambda x: x[0])

            # Select 2 sharp, genuinely diverse exploiters (higher LR + exploration, 85%x2 early stop, <25% fast-fail):
            #   1) r1_hunter:    seeded from champ, pure R1 (--no-drills), lr=1e-4, ent=0.0010 -> 0.00015
            #   2) macro_hunter: seeded from strongest distinct basin (Farm lineage if configured, else #1 worst opp),
            #                    drill_mix=True (R1 + R11/R17/R21 macro drills), lr=1e-4, ent=0.0012 -> 0.00020
            worst_candidates = [p for _wr, p in scores if p.resolve() != latest.resolve()]
            worst1_p = worst_candidates[0] if len(worst_candidates) >= 1 else latest

            macro_seed_p = worst1_p
            macro_is_farm = False
            if args.farm_exploiter_seed:
                prev_farm_exps = sorted(
                    [
                        p for p in ckpt_dir.glob("league_exploiter_c*_farm_macro.pt")
                        if (m := re.search(r"_c(\d+)_farm_macro", p.name)) and int(m.group(1)) <= cyc
                    ] + [
                        p for p in ckpt_dir.glob("league_exploiter_c*_macro_hunter.pt")
                        if (m := re.search(r"_c(\d+)_macro_hunter", p.name)) and int(m.group(1)) < cyc
                    ],
                    key=lambda p: p.stat().st_mtime,
                )
                cand_farm = prev_farm_exps[-1] if prev_farm_exps else (ROOT / args.farm_exploiter_seed)
                if cand_farm.exists():
                    macro_seed_p = cand_farm
                    macro_is_farm = True
                    log(f"  Macro/Farm exploiter lineage seed: {macro_seed_p.name}")

            exp_specs = [
                ("r1_hunter", latest, latest, False, "0.00020", "0.00005"),
                ("macro_hunter", macro_seed_p, latest, True, "0.00025", "0.00005"),
            ]
            # Conditional cross-architecture v2 exploiter: only run when champ live H2H vs v2 target < 85.0%!
            if args.v2_exploiter_target and args.v2_exploiter_every > 0:
                v2_target_p = ROOT / args.v2_exploiter_target
                if v2_target_p.exists() and ((cyc - start_cyc) % args.v2_exploiter_every == 0):
                    v2_pol, v2_dim, _ = load_any_policy(v2_target_p, dev)
                    s2r_v2t = s2r_v3 if v2_dim >= V3_OBS_DIM else s2r_v2
                    v2_wr, v2_r = eval_h2h_v3(
                        champ_pol, v2_pol, v2_dim, dev, s2r_v3, s2r_v2t, None, 0, n=args.eval_games, drill=False
                    )
                    del v2_pol
                    if v2_wr < 85.0:
                        log(f"  v2 target {v2_target_p.name} check: champ WR={v2_wr:.1f}% (R{v2_r:.1f}) < 85% -> queueing v2 exploiter")
                        exp_specs.append((f"v2_{v2_target_p.stem[-3:]}", latest, v2_target_p, True, "0.00020", "0.00005"))
                    else:
                        log(f"  v2 target {v2_target_p.name} check: champ WR={v2_wr:.1f}% (R{v2_r:.1f}) >= 85% -> skipping redundant v2 exploiter")

            # Free parent GPU model allocations before spawning child train_ppo.py subprocesses!
            del champ_pol
            if dev.type == "cuda":
                torch.cuda.empty_cache()

        # 2. Train & gate sharp multi-horizon exploiters (85% x 2 early stop, <25% fast-fail!)
        admitted: list[Path] = []
        for tag, seed_p, target_p, use_drills, ent_start, ent_end in exp_specs:
            if deadline is not None and time.time() >= deadline:
                break
            exp_out = ckpt_dir / f"league_exploiter_c{cyc}_{tag}.pt"
            exp_dir = ckpt_dir / f"tmp_exp_{cyc}_{tag}"
            seed_upd = ckpt_update(seed_p)
            is_cross_v2 = target_p.resolve() != latest.resolve()
            is_macro_farm = (tag == "macro_hunter") and macro_is_farm
            exp_maps = "data/offside.toml" if (is_cross_v2 and (ROOT / "data" / "offside.toml").exists()) else args.maps
            exp_synth = 0 if is_cross_v2 else args.synthetic_maps
            exp_lr = "6.0e-5"
            exp_budget = int(args.farm_exploiter_updates) if is_macro_farm else int(args.exploit_updates)
            exp_args = [
                "--v3",
                "--maps", exp_maps,
                "--synthetic-maps", str(exp_synth),
                "--sim2real",
                "--num-envs", str(exp_num_envs),
                "--num-minibatches", str(exp_num_mbs),
                "--rollout-steps", str(args.rollout_steps),
                "--ppo-epochs", str(args.ppo_epochs),
                "--pipeline",
                "--shaping-start", "0.0", "--shaping-end", "0.0",
                "--hidden", "768", "--gru-dim", "512",
                "--lr", exp_lr,
                "--critic-warmup-updates", "25",
                "--lr-warmup-updates", "25",
                "--vf-coef", str(args.main_vf_coef),
                "--target-kl", "0.015",
                "--ent-coef", ent_start, "--ent-coef-end", ent_end,
                "--curriculum-updates", "0",
                "--total-updates", str(seed_upd + exp_budget),
                "--fresh-schedule",
                "--resume", str(seed_p),
                "--exploiter-target", str(target_p),
                "--exploiter-out", str(exp_out),
                "--exploiter-stop-wr", "85.0",
                "--exploiter-stop-streak", "2",
                "--exploiter-fail-wr", "25.0",
                "--save-every", "200", "--log-every", "50",
                "--ckpt-dir", str(exp_dir),
                "--run-name", f"{arch_prefix}_c{cyc}_exp_{tag}",
            ]
            if is_macro_farm and args.farm_exploiter_bc_kl_ckpt and args.farm_exploiter_bc_kl > 0.0:
                bc_kl_p = ROOT / args.farm_exploiter_bc_kl_ckpt
                if bc_kl_p.exists():
                    farm_kl = args.farm_exploiter_bc_kl * (0.4 if ("farm_macro" in seed_p.name or "macro_hunter" in seed_p.name) else 1.0)
                    exp_args.extend([
                        "--bc-kl-ckpt", str(bc_kl_p),
                        "--bc-kl-coef", f"{farm_kl:.4f}",
                        "--bc-kl-coef-end", "0.0",
                    ])
            if not use_drills:
                exp_args.append("--no-drills")
            if args.async_ppo:
                exp_args.append("--async-ppo")
            else:
                exp_args.append("--no-async-ppo")
            run_train(exp_args, f"Cycle {cyc} Exploiter ({tag}, drills={use_drills}, target={target_p.name})")
            if exp_out.exists():
                epol, _, _ = load_any_policy(exp_out, dev)
                if is_cross_v2:
                    tpol, tdim, _ = load_any_policy(target_p, dev)
                    s2r_t = s2r_v3 if tdim >= V3_OBS_DIM else s2r_v2
                    ewr_t, er_t = eval_h2h_v3(
                        epol, tpol, tdim, dev, s2r_v3, s2r_t, None, 0, n=args.eval_games, drill=False
                    )
                    del tpol
                    champ_pol, _, _ = load_any_policy(latest, dev)
                    ewr_c, er_c = eval_h2h_v3(
                        epol, champ_pol, V3_OBS_DIM, dev, s2r_v3, s2r_v3, map_paths, min(8, args.synthetic_maps), n=args.eval_games, drill=False
                    )
                    del champ_pol, epol
                    if dev.type == "cuda":
                        torch.cuda.empty_cache()
                    log(f"  Gate {exp_out.name} vs {target_p.name}: WR={ewr_t:.1f}% (R{er_t:.1f}) | vs Champ: WR={ewr_c:.1f}% (R{er_c:.1f})")
                    if ewr_t >= 65.0 or ewr_c >= 55.0:
                        admitted.append(exp_out)
                        log(f"  ADMITTED cross-arch {exp_out.name} into v3 PFSP pool!")
                    else:
                        exp_out.unlink(missing_ok=True)
                        log(f"  DROPPED cross-arch {exp_out.name} (vs target {ewr_t:.1f}%, vs champ {ewr_c:.1f}%)")
                else:
                    champ_pol, _, _ = load_any_policy(latest, dev)
                    ewr_r1, er_r1 = eval_h2h_v3(
                        epol, champ_pol, V3_OBS_DIM, dev, s2r_v3, s2r_v3, map_paths, min(8, args.synthetic_maps), n=args.eval_games, drill=False
                    )
                    if use_drills:
                        ewr_dr, er_dr = eval_h2h_v3(
                            epol, champ_pol, V3_OBS_DIM, dev, s2r_v3, s2r_v3, map_paths, min(8, args.synthetic_maps), n=args.eval_games, drill=True
                        )
                        gate_wr = max(ewr_r1, ewr_dr)
                        log(f"  Gate {exp_out.name} vs Champ: R1={ewr_r1:.1f}% (R{er_r1:.1f}) | Drill={ewr_dr:.1f}% (R{er_dr:.1f})")
                    else:
                        gate_wr = ewr_r1
                        log(f"  Gate {exp_out.name} vs Champ: R1={ewr_r1:.1f}% (R{er_r1:.1f})")
                    del epol, champ_pol
                    if dev.type == "cuda":
                        torch.cuda.empty_cache()
                    if gate_wr >= 60.0:
                        admitted.append(exp_out)
                        log(f"  ADMITTED {exp_out.name} into v3 PFSP pool!")
                    else:
                        exp_out.unlink(missing_ok=True)
                        log(f"  DROPPED {exp_out.name} (best gate WR {gate_wr:.1f}% < 60%)")
            shutil.rmtree(exp_dir, ignore_errors=True)

        if deadline is not None and time.time() >= deadline:
            break

        # 3. Main PFSP Dual-Self-Play League Cycle (100% pure zero-shaping RL!)
        prev_champ = ARCHIVE_DIR / f"{arch_prefix}_c{cyc-1}.pt"
        if not prev_champ.exists():
            shutil.copy2(latest, prev_champ)

        cyc_warmup = args.main_warmup if cyc == start_cyc else min(25, args.main_warmup)
        cyc_critic_warmup = args.main_critic_warmup if (cyc == start_cyc and base_upd == 0) else 0
        league_save_every = max(250, args.main_updates // 3)
        main_args = [
            "--v3",
            "--maps", args.maps,
            "--synthetic-maps", str(args.synthetic_maps),
            "--sim2real",
            "--num-envs", str(args.num_envs),
            "--num-minibatches", str(args.num_minibatches),
            "--rollout-steps", str(args.rollout_steps),
            "--ppo-epochs", str(args.ppo_epochs),
            "--pipeline",
            "--dual-selfplay",
            "--shaping-start", "0.0", "--shaping-end", "0.0",
            "--hidden", "768", "--gru-dim", "512",
            "--lr", str(args.main_lr),
            "--lr-warmup-updates", str(cyc_warmup),
            "--critic-warmup-updates", str(cyc_critic_warmup),
            "--vf-coef", str(args.main_vf_coef),
            "--target-kl", str(args.main_target_kl),
            "--ent-coef", str(args.main_ent), "--ent-coef-end", str(args.main_ent_end),
            "--curriculum-updates", "0",
            "--total-updates", str(base_upd + args.main_updates),
            "--fresh-schedule",
            "--resume", str(latest),
            "--save-every", "250",
            "--league-save-every", str(league_save_every),
            "--log-every", "50",
            "--ckpt-dir", str(ckpt_dir),
            "--eval-replay", f"replays/{arch_prefix}_c{cyc}.json",
            "--run-name", f"{arch_prefix}_c{cyc}_main",
        ]
        if args.multi_loadout:
            main_args.append("--multi-loadout")
        if args.async_ppo:
            main_args.append("--async-ppo")
        else:
            main_args.append("--no-async-ppo")
        run_train(main_args, f"Cycle {cyc} Main League")

        # 4. Benchmark new champion across Full R1 H2H + Macro Drill H2H + Farm/Jugg/Ace Audit + Phase-2 Meta Bots!
        new_pol, _, _ = load_any_policy(latest, dev)
        arch_path = ARCHIVE_DIR / f"{arch_prefix}_c{cyc}.pt"
        shutil.copy2(latest, arch_path)

        prev_pol, prev_dim, _ = load_any_policy(prev_champ, dev)
        wr_prev, r_prev = eval_h2h_v3(
            new_pol, prev_pol, prev_dim, dev, s2r_v3, s2r_v3, map_paths, min(8, args.synthetic_maps), n=args.eval_games, drill=False
        )
        wr_prev_dr, r_prev_dr = eval_h2h_v3(
            new_pol, prev_pol, prev_dim, dev, s2r_v3, s2r_v3, map_paths, min(8, args.synthetic_maps), n=args.eval_games, drill=True
        )

        bench = benchmark_policy(
            new_pol, dev, s2r_v3, s2r_v2, map_paths, args.synthetic_maps, args.eval_games, args.multi_loadout,
            v3_anchor_names=v3_anchor_names,
        )
        pf = bench["profarm_audit"]

        del new_pol, prev_pol
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        summary = (
            f"## Cycle {cyc} ({datetime.now().strftime('%Y-%m-%d %H:%M')}) — `{arch_path.name}`\n"
            f"- Admitted exploiters: {[p.name for p in admitted]}\n"
            f"- vs ProFarmBot (12 maps): **{pf['wr']:.1f}%** (R{pf['avg_r']:.1f}) | "
            f"maxFarms={pf['max_farms']:.2f} PlaceFarm={pf['place_farm']:.2f} UpgFarmP1={pf['upg_farm_p1']:.2f} "
            f"Jugg40={pf['jugg40_pct']:.0f}% PlaceAce={pf['place_ace']:.2f} pgain={pf['pgain']:.2f}\n"
            f"- Full R1 H2H vs Prior Champ (`{prev_champ.name}`): **{wr_prev:.1f}%** (avgR {r_prev:.1f})\n"
            f"- Macro Drill H2H (R13/R17/R22) vs Prior Champ (`{prev_champ.name}`): **{wr_prev_dr:.1f}%** (avgR {r_prev_dr:.1f})\n"
            f"- Full R1 H2H vs Fixed v3 Anchors: {', '.join(bench['v3_r1']) if bench['v3_r1'] else 'n/a'}\n"
            f"- Full R1 H2H vs Offside v2 Anchors: {', '.join(bench['v2_r1']) if bench['v2_r1'] else 'n/a'}\n"
            f"- Macro Drill H2H (R13/R17/R22) vs Fixed v3 Anchors: {', '.join(bench['v3_drill']) if bench['v3_drill'] else 'n/a'}\n"
            f"- Macro Drill H2H (R13/R17/R22) vs Offside v2 Anchors: {', '.join(bench['v2_drill']) if bench['v2_drill'] else 'n/a'}\n"
            + (f"- Phase-2 Meta Bots (all 9): {', '.join(bench['meta_bots'])}\n" if bench["meta_bots"] else "")
            + "\n"
        )
        with log_md.open("a", encoding="utf-8") as f:
            f.write(summary)
        log(summary.strip())


if __name__ == "__main__":
    main()
