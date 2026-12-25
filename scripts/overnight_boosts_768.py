"""
Autonomous Overnight Multi-Basin Exploiter + League Self-Play Orchestrator
for 768/512 Boosts-Only BTDB1 Offside DFA.

Runs continuous cycles:
  1. Scout current champion vs all active elite PFSP opponents -> pick 3 multi-basin seeds:
     (Self, #1 worst matchup, #2 worst matchup).
  2. Train all 3 exploiters (328M pure R1 steps each, live 2s dashboard telemetry).
  3. Gate all 3 exploiters (64 games vs champ R1/Drills + ProFarm v8.1 + Agro);
     admit all candidates with >= 60% WR vs champ into PFSP.
  4. Prune PFSP pool to tight elite set (recent champs + hardest historical anchors + admitted exploiters).
  5. Run 1.0B-step Main Cycle (5,310 updates, Hybrid Dual-SP + R1-filtered PFSP + ProFarm v8.1 + drills).
  6. Benchmark all new snapshots + prior champ + any broad exploiter across 64 games/matchup.
  7. Archive, promote new #1 champion in btdb_live/run_live.py, append scoreboard to logs/overnight_log.md.
  8. Repeat cleanly until --until local wall-clock deadline.
"""

from __future__ import annotations

import argparse
from datetime import datetime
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
from rl.train_ppo import OffsideDFAGruPolicy, build_sim2real_obs_mask

PYTHON = str(ROOT / ".venv" / "Scripts" / "python.exe")
CKPT_DIR = ROOT / "checkpoints_v2_boosts"
ARCHIVE_DIR = ROOT / "checkpoints_archive"
RUNS_DIR = ROOT / "logs" / "runs"
OVERNIGHT_LOG = ROOT / "logs" / "overnight_log.md"
RUN_LIVE_PY = ROOT / "btdb_live" / "run_live.py"
STATE_FILE = ROOT / "logs" / "overnight_boosts_state.json"

SEND_NAMES = re.findall(r'^name\s*=\s*"([^"]+)"', (ROOT / "data" / "sends.toml").read_text(encoding="utf-8"), re.M)
ACT_NAMES = (
    ["Noop"] + [f"Dart@Z{i}" for i in range(16)] + ["Farm"] + [f"Ace@A{i}" for i in range(4)]
    + ["UpgDartP1", "UpgDartP2", "UpgFarmP1", "UpgFarmP2", "UpgAceP1", "UpgAceP2",
       "SellFarm", "SellDart", "CollectBank", "AcePath", "SMFC", "GZ", "TowerBoost", "BloonBoost"]
    + SEND_NAMES[:23] + ["SpikeExit", "SpikeMid", "SellAce", "ToggleTarget"] + SEND_NAMES[23:]
)


SEND_ACT_INDICES = frozenset(i for i, nm in enumerate(ACT_NAMES) if nm in SEND_NAMES)


def log(msg: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def load_policy(path: Path, dev: torch.device) -> OffsideDFAGruPolicy:
    sd = torch.load(str(path), map_location=dev, weights_only=False)["model"]
    m = OffsideDFAGruPolicy(796, 63, sd["encoder.0.weight"].shape[0], sd["actor.weight"].shape[1]).to(dev).eval()
    m.load_state_dict(sd)
    return m


def ckpt_update(path: Path) -> int:
    c = torch.load(str(path), map_location="cpu", weights_only=False)
    return int(c.get("update", 0))


@torch.no_grad()
def eval_bot(pol: OffsideDFAGruPolicy, mode: int, dev: torch.device, s2r: torch.Tensor, n: int = 64) -> tuple[float, float]:
    env = btdb_env.VecOffsideEnv("data", n, 5, 20000, mode, 0.0, False)
    o0, m0, _, _ = env.reset()
    hx = pol.init_hidden(n, dev)
    dm = np.zeros(n, dtype=np.bool_)
    w = np.zeros(n, dtype=np.float32)
    r = np.zeros(n, dtype=np.int32)
    dummy = np.zeros(n, dtype=np.int64)
    for _ in range(3600):
        ot = torch.from_numpy(o0).to(dev) * s2r
        ot[:, 28:220] *= torch.empty((n, 192), device=dev).uniform_(0.85, 1.15)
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
def eval_h2h(a: OffsideDFAGruPolicy, b: OffsideDFAGruPolicy, dev: torch.device, s2r: torch.Tensor, n: int = 64, drill: bool = False) -> tuple[float, float, float]:
    env = btdb_env.VecOffsideEnv("data", n, 5, 20000, 0, 0.0, drill)
    o0, m0, o1, m1 = env.reset()
    h0, h1 = a.init_hidden(n, dev), b.init_hidden(n, dev)
    dm = np.zeros(n, dtype=np.bool_)
    w = np.zeros(n, dtype=np.float32)
    r = np.zeros(n, dtype=np.int32)
    farms_tot = 0
    for _ in range(3600):
        ot0 = torch.from_numpy(o0).to(dev) * s2r
        ot1 = torch.from_numpy(o1).to(dev) * s2r
        ot0[:, 28:220] *= torch.empty((n, 192), device=dev).uniform_(0.85, 1.15)
        ot1[:, 28:220] *= torch.empty((n, 192), device=dev).uniform_(0.85, 1.15)
        a0, _, _, h0 = a.act(ot0, torch.from_numpy(m0).to(dev), h0, deterministic=False)
        a1, _, _, h1 = b.act(ot1, torch.from_numpy(m1).to(dev), h1, deterministic=False)
        a0n = a0.cpu().numpy()
        farms_tot += int(((a0n == 17) & (~dm)).sum())
        res = env.step(a0n, a1.cpu().numpy())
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
    return 100.0 * float(w.mean()), float(r.mean()), farms_tot / n


@torch.no_grad()
def audit_one(pol: OffsideDFAGruPolicy, mode: int, opp: OffsideDFAGruPolicy | None, dev: torch.device, s2r: torch.Tensor) -> str:
    env = btdb_env.VecOffsideEnv("data", 1, 5, 20000, mode, 0.0, False)
    o0, m0, o1, m1 = env.reset()
    h0 = pol.init_hidden(1, dev)
    h1 = opp.init_hidden(1, dev) if opp is not None else None
    seq = []
    farms = fupg = dp1 = aces = tb = bb = spk = sends = 0
    end_r = win = 0
    for _ in range(3600):
        ot0 = torch.from_numpy(o0).to(dev) * s2r
        a0, _, _, h0 = pol.act(ot0, torch.from_numpy(m0).to(dev), h0, deterministic=True)
        if opp is not None:
            ot1 = torch.from_numpy(o1).to(dev) * s2r
            a1, _, _, h1 = opp.act(ot1, torch.from_numpy(m1).to(dev), h1, deterministic=True)
            a1n = a1.cpu().numpy()
        else:
            a1n = np.zeros(1, dtype=np.int64)
        ai = int(a0.item())
        cur_r = int(round(float(o0[0, 0]) * 40.0))
        if ai == 17:
            farms += 1
        elif ai in (24, 25):
            fupg += 1
        elif ai == 22:
            dp1 += 1
        elif 18 <= ai <= 21:
            aces += 1
        elif ai == 34:
            tb += 1
        elif ai == 35:
            bb += 1
        elif ai in (59, 60):
            spk += 1
        elif ai in SEND_ACT_INDICES:
            sends += 1
        if ai not in (0, 62) and len(seq) < 16:
            seq.append(f"R{cur_r}:{ACT_NAMES[ai]}")
        res = env.step(np.array([ai], dtype=np.int64), a1n)
        o0, m0, o1, m1 = res[0], res[1], res[2], res[3]
        if res[6][0] > 0.5:
            end_r, win = int(res[7][0]), int(res[8][0])
            break
    return f"R{end_r} ({win:+d}) F={farms}(+{fupg}) A={aces} TB={tb} BB={bb} Spk={spk} Snd={sends} | {' -> '.join(seq[:10])}"


def save_slim_ckpt(src: Path, dst: Path) -> None:
    """Copy checkpoint keeping only model weights + metadata (12.8 MB instead of 38.5 MB)."""
    c = torch.load(str(src), map_location="cpu", weights_only=False)
    slim = {"model": c["model"], "update": int(c.get("update", 0))}
    if "win_rate" in c:
        slim["win_rate"] = c["win_rate"]
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(slim, str(dst))


def rotate_dashboard_runs() -> None:
    arch = RUNS_DIR / "archive"
    arch.mkdir(parents=True, exist_ok=True)
    for p in RUNS_DIR.glob("*.json"):
        try:
            shutil.move(str(p), str(arch / p.name))
        except Exception:
            pass
    # Keep archive bounded to last 30 files
    old = sorted(arch.glob("*.json"), key=lambda f: f.stat().st_mtime, reverse=True)
    for p in old[30:]:
        try:
            p.unlink()
        except Exception:
            pass


def run_train_subprocess(cmd: list[str], label: str) -> tuple[bool, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    log(f"LAUNCH {label}: {' '.join(cmd[2:])}")
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    tail = "\n".join((proc.stdout or "").splitlines()[-8:])
    if proc.returncode != 0:
        err_tail = "\n".join((proc.stderr or "").splitlines()[-12:])
        log(f"ERROR {label} exited {proc.returncode} after {dt:.1f}s:\n{tail}\n{err_tail}")
        return False, tail
    log(f"DONE {label} in {dt/60.0:.1f}m:\n{tail}")
    return True, tail


def update_run_live_default(ckpt_filename: str) -> None:
    text = RUN_LIVE_PY.read_text(encoding="utf-8")
    needle = 'PROJECT_ROOT / "checkpoints_archive" / "'
    if f'"{ckpt_filename}"' in text:
        return
    # Insert right after `candidates.extend([`
    target = "    candidates.extend([\n"
    replacement = f'    candidates.extend([\n        PROJECT_ROOT / "checkpoints_archive" / "{ckpt_filename}",\n'
    if target in text:
        RUN_LIVE_PY.write_text(text.replace(target, replacement, 1), encoding="utf-8")
        log(f"Promoted {ckpt_filename} to #1 default in btdb_live/run_live.py")


def list_active_pfsp() -> list[Path]:
    res = []
    for pat in ("league_gru_*.pt", "league_exploiter_*.pt"):
        res.extend(sorted(CKPT_DIR.glob(pat)))
    return res


def prune_pfsp_pool(cycle_num: int, keep_paths: set[Path], new_champ_path: Path, scout_wrs: dict[Path, float], max_pool: int = 11) -> list[Path]:
    """Archive weak/stale intermediates so PFSP stays razor-sharp (<= max_pool opponents)."""
    arch = CKPT_DIR / f"archive_c{cycle_num}"
    arch.mkdir(parents=True, exist_ok=True)

    # First move intermediate cycle snapshots (keep only explicit keep_paths + newly admitted exploiters + hardest anchors)
    all_cur = list_active_pfsp()
    keep: list[Path] = []
    keep_set: set[Path] = set()

    def add_keep(p: Path):
        if p.exists() and p not in keep_set:
            keep.append(p)
            keep_set.add(p)

    # Always keep the new champion and explicit keep_paths (new exploiters + recent champs)
    add_keep(new_champ_path)
    for p in sorted(keep_paths):
        add_keep(p)

    # Fill remaining slots with the HARDEST opponents for the champion (lowest champ WR!)
    remaining = [p for p in all_cur if p not in keep_set]
    remaining.sort(key=lambda p: scout_wrs.get(p, 75.0))
    for p in remaining:
        if len(keep) >= max_pool:
            break
        add_keep(p)

    # Move everything else to archive_c{cycle_num}
    for p in all_cur:
        if p not in keep_set:
            try:
                shutil.move(str(p), str(arch / p.name))
            except Exception:
                pass
    log(f"PFSP pool pruned to {len(keep)} elite opponents: {[p.name for p in keep]}")
    return keep


def run_cycle(cycle_num: int, champ_path: Path, champ_label: str, deadline: datetime, lr_main: float, exp_updates: int, main_updates: int) -> tuple[Path, str, float, float]:
    dev = torch.device("cuda")
    s2r = build_sim2real_obs_mask(796, dev, torch.float32)

    log("=" * 72)
    log(f"STARTING CYCLE {cycle_num} | Champion: {champ_label} ({champ_path.name}) | lr={lr_main:.1e}")
    log("=" * 72)

    # 1. Scout champion vs all active PFSP opponents to find #1 and #2 worst matchups
    champ_pol = load_policy(champ_path, dev)
    active_pool = list_active_pfsp()
    scout_wrs: dict[Path, float] = {}
    for p in active_pool:
        try:
            opp = load_policy(p, dev)
            wr, _, _ = eval_h2h(champ_pol, opp, dev, s2r, n=48, drill=False)
            scout_wrs[p] = wr
        except Exception as e:
            log(f"  Skip unreadable pool ckpt {p.name}: {e}")

    # Pick top 2 worst matchups (strictly excluding copies of the current champion!)
    champ_skip_tags = (f"c{cycle_num-1}_champ", f"champ_c{cycle_num-1}")
    ranked_hard = sorted(
        [
            (wr, p) for p, wr in scout_wrs.items()
            if p.resolve() != champ_path.resolve() and not any(t in p.name for t in champ_skip_tags)
        ],
        key=lambda x: x[0],
    )
    log("Champion scout WRs vs active pool (hardest first): " + ", ".join(f"{p.name}={wr:.1f}%" for wr, p in ranked_hard[:6]))

    seeds: list[tuple[str, Path, str]] = [("Self", champ_path, "self")]
    for idx, (wr, p) in enumerate(ranked_hard[:2], start=1):
        tag = f"W{idx}_{p.stem[-10:]}"
        seeds.append((tag, p, f"worst{idx} ({wr:.0f}%)"))

    # Release GPU memory before spawning training subprocesses
    del champ_pol
    torch.cuda.empty_cache()

    # 2. Train 3 multi-basin exploiters vs frozen champion
    rotate_dashboard_runs()
    cand_dir = CKPT_DIR / f"exp{cycle_num}_candidates"
    cand_dir.mkdir(parents=True, exist_ok=True)
    trained_cands: list[tuple[str, Path, str]] = []

    for i, (tag, seed_path, note) in enumerate(seeds, start=1):
        if datetime.now() >= deadline:
            log("Deadline reached during exploiter phase; stopping cleanly.")
            return champ_path, champ_label, lr_main, 0.0
        u0 = ckpt_update(seed_path)
        u_end = u0 + exp_updates
        out_p = cand_dir / f"exp{cycle_num}_{tag.lower()}.pt"
        run_name = f"[C{cycle_num} {i}/3] Exp{cycle_num}_{tag} ({note})"
        cmd = [
            PYTHON, "rl/train_ppo.py",
            "--data-dir", "data",
            "--ckpt-dir", str(CKPT_DIR),
            "--resume", str(seed_path),
            "--exploiter-target", str(champ_path),
            "--exploiter-out", str(out_p),
            "--exploiter-stop-wr", "90.0",
            "--exploiter-stop-streak", "2",
            "--run-name", run_name,
            "--hidden", "768", "--gru-dim", "512",
            "--num-envs", "2048", "--frame-skip", "5", "--max-ticks", "20000",
            "--rollout-steps", "64", "--bptt-chunk", "32",
            "--total-updates", str(u_end), "--curriculum-updates", "0",
            "--ppo-epochs", "1", "--num-minibatches", "4",
            "--lr", "5.0e-5", "--clip-coef", "0.15", "--gamma", "0.9998",
            "--ent-coef", "0.0025", "--ent-coef-end", "0.0005",
            "--shaping-start", "0.0", "--shaping-end", "0.0",
            "--fresh-schedule", "--no-drills", "--pipeline",
            "--sim2real", "--sim2real-bloon-noise", "0.15",
            "--log-every", "250",
        ]
        ok, _ = run_train_subprocess(cmd, run_name)
        if ok and out_p.exists():
            trained_cands.append((f"Exp{cycle_num}_{tag}", out_p, note))

    # 3. Gate exploiters (>= 60% WR in 64-game eval vs frozen champion)
    champ_pol = load_policy(champ_path, dev)
    admitted: list[tuple[str, Path, float, float, float, float]] = []
    gate_lines = []
    for name, path, note in trained_cands:
        pol = load_policy(path, dev)
        wc, rc, fpg = eval_h2h(pol, champ_pol, dev, s2r, n=64, drill=False)
        wcd, _, _ = eval_h2h(pol, champ_pol, dev, s2r, n=64, drill=True)
        wp, _ = eval_bot(pol, 5, dev, s2r, n=64)
        wa, _ = eval_bot(pol, 2, dev, s2r, n=64)
        verdict = "ADMIT" if wc >= 60.0 else "DROP"
        line = f"  {name:18s} ({note:16s}) | vsChamp={wc:5.1f}% (R{rc:4.1f}, F={fpg:.2f}) | Drl={wcd:5.1f}% | ProF8={wp:3.0f}% | Agro={wa:3.0f}% | {verdict}"
        log(line)
        gate_lines.append(line)
        if wc >= 60.0:
            dest = CKPT_DIR / f"league_exploiter_c{cycle_num}_{name.lower()}.pt"
            save_slim_ckpt(path, dest)
            admitted.append((name, dest, wc, wcd, wp, wa))
    del champ_pol
    torch.cuda.empty_cache()
    # Clean up temporary candidate checkpoints to preserve disk space
    shutil.rmtree(cand_dir, ignore_errors=True)

    # Prune PFSP pool BEFORE Cycle so Cycle sees tight elite pool + newly admitted exploiters
    champ_in_pool = CKPT_DIR / f"league_gru_champ_c{cycle_num-1}.pt"
    save_slim_ckpt(champ_path, champ_in_pool)
    keep_before = {champ_in_pool} | {p for _, p, *_ in admitted}
    active_for_cycle = prune_pfsp_pool(cycle_num, keep_before, champ_in_pool, scout_wrs, max_pool=10)

    # Check remaining time before launching 1.0B main cycle (~18 min)
    mins_left = (deadline - datetime.now()).total_seconds() / 60.0
    if mins_left < 20.0:
        log(f"Only {mins_left:.1f}m left before deadline; skipping Cycle {cycle_num} main run to exit cleanly.")
        return champ_path, champ_label, lr_main, 0.0

    # 4. Run 1.0B-step Main Cycle
    rotate_dashboard_runs()
    u0 = ckpt_update(champ_path)
    u_end = u0 + main_updates
    # Record existing league_gru_u* so we know which snapshots are NEW from this cycle
    pre_snaps = set(CKPT_DIR.glob("league_gru_u*.pt"))
    main_label = f"Cycle {cycle_num} (768/512 Boosts-Only)"
    cmd = [
        PYTHON, "rl/train_ppo.py",
        "--data-dir", "data",
        "--ckpt-dir", str(CKPT_DIR),
        "--resume", str(champ_path),
        "--run-name", main_label,
        "--hidden", "768", "--gru-dim", "512",
        "--num-envs", "2048", "--frame-skip", "5", "--max-ticks", "20000",
        "--rollout-steps", "64", "--bptt-chunk", "32",
        "--total-updates", str(u_end), "--curriculum-updates", "0",
        "--league-save-every", "600", "--save-every", "200",
        "--ppo-epochs", "1", "--num-minibatches", "4",
        "--lr", f"{lr_main:.2e}", "--clip-coef", "0.15", "--gamma", "0.9998",
        "--ent-coef", "0.002", "--ent-coef-end", "0.0004",
        "--shaping-start", "0.0", "--shaping-end", "0.0",
        "--fresh-schedule", "--dual-selfplay", "--pipeline",
        "--sim2real", "--sim2real-bloon-noise", "0.15",
        "--log-every", "250",
    ]
    ok, main_tail = run_train_subprocess(cmd, main_label)
    if not ok:
        log(f"Cycle {cycle_num} main run failed; keeping {champ_label} and reducing LR.")
        return champ_path, champ_label, max(3.5e-5, lr_main * 0.85), 0.0

    # 5. Benchmark all new Cycle snapshots + prior champion + any strong all-around admitted exploiter
    new_snaps = sorted(set(CKPT_DIR.glob("league_gru_u*.pt")) - pre_snaps)
    # Keep the last 6 snapshots + latest_gru.pt
    eval_cands: list[tuple[str, Path, bool]] = [(champ_label, champ_path, False)]
    for name, p, wc, wcd, wp, wa in admitted:
        if wp >= 80.0 and wa >= 90.0:
            eval_cands.append((name, p, True))
    for p in new_snaps[-6:]:
        eval_cands.append((f"B{cycle_num}_{p.stem.split('_')[-1]}", p, True))
    latest_p = CKPT_DIR / "latest_gru.pt"
    if latest_p.exists():
        eval_cands.append((f"B{cycle_num}_u{u_end}", latest_p, True))

    # Build consistent benchmark suite: ProF8, Agro, PrevChamp R1, PrevChamp Drills, + top 6 active PFSP opponents
    bench_opps: list[tuple[str, OffsideDFAGruPolicy]] = []
    champ_pol = load_policy(champ_path, dev)
    seen_opps = {champ_path.resolve()}
    for p in ([x[1] for x in admitted] + active_for_cycle):
        if len(bench_opps) >= 6:
            break
        if p.exists() and p.resolve() not in seen_opps:
            bench_opps.append((p.stem.replace("league_exploiter_", "E_").replace("league_gru_", "")[:8], load_policy(p, dev)))
            seen_opps.add(p.resolve())

    hdr_cols = ["ProF8", "Agro", "vsPrv", "PrvDr"] + [lbl for lbl, _ in bench_opps] + ["Mean"]
    log(f"=== CYCLE {cycle_num} BENCHMARK ({len(eval_cands)} candidates x {len(hdr_cols)-1} matchups x 64 games) ===")
    log(f"{'Model':16s} | " + " | ".join(f"{c:>6s}" for c in hdr_cols))

    rows_md = []
    prev_mean = -1.0
    best_cand = (champ_label, champ_path, -1.0, {})
    for cname, cpath, eligible in eval_cands:
        pol = load_policy(cpath, dev)
        wp, _ = eval_bot(pol, 5, dev, s2r, n=64)
        wa, _ = eval_bot(pol, 2, dev, s2r, n=64)
        wprv, _, _ = eval_h2h(pol, champ_pol, dev, s2r, n=64, drill=False)
        wprvd, _, _ = eval_h2h(pol, champ_pol, dev, s2r, n=64, drill=True)
        scores = [wp, wa, wprv, wprvd]
        opp_map = {"ProF8": wp, "Agro": wa, "vsPrv": wprv, "PrvDr": wprvd}
        for lbl, opol in bench_opps:
            w_o, _, _ = eval_h2h(pol, opol, dev, s2r, n=64, drill=False)
            scores.append(w_o)
            opp_map[lbl] = w_o
        mean_wr = float(np.mean(scores))
        row_str = f"{cname:16s} | " + " | ".join(f"{s:5.1f}%" for s in scores) + f" | {mean_wr:5.1f}%"
        log(row_str)
        rows_md.append(f"  - `{cname}`: **`{mean_wr:.1f}%`** (`ProF8={wp:.0f}%`, `Agro={wa:.0f}%`, `vsPrev={wprv:.1f}%`, `Drills={wprvd:.1f}%`)")
        if cname == champ_label:
            prev_mean = mean_wr
        if eligible and wp >= 80.0 and wa >= 90.0 and mean_wr > best_cand[2]:
            best_cand = (cname, cpath, mean_wr, opp_map)

    # Decide promotion: promote if best eligible candidate beats previous champion's Mean WR (with healthy bot anchors)
    promoted = False
    new_champ_path = champ_path
    new_champ_label = champ_label
    next_lr = lr_main

    if best_cand[2] > prev_mean + 0.5:
        promoted = True
        arch_name = f"v2_boosts_768_c{cycle_num}.pt"
        arch_dest = ARCHIVE_DIR / arch_name
        save_slim_ckpt(best_cand[1], arch_dest)
        new_champ_path = arch_dest
        new_champ_label = best_cand[0]
        update_run_live_default(arch_name)
        log(f"PROMOTED NEW #1 CHAMPION: {new_champ_label} -> {arch_dest.name} (Mean {prev_mean:.1f}% -> {best_cand[2]:.1f}%)!")
    else:
        log(f"NO PROMOTION in Cycle {cycle_num} (best={best_cand[0]} {best_cand[2]:.1f}% <= prev={champ_label} {prev_mean:.1f}%); keeping {champ_label}.")
        if best_cand[2] < prev_mean - 5.0:
            next_lr = max(3.5e-5, lr_main * 0.85)
            log(f"Lowering LR for next cycle to {next_lr:.2e} to stabilize.")

    # Quick audit of new champion
    win_pol = load_policy(new_champ_path, dev)
    aud_pf = audit_one(win_pol, 5, None, dev, s2r)
    aud_mir = audit_one(win_pol, 0, win_pol, dev, s2r)
    del win_pol, champ_pol, bench_opps
    torch.cuda.empty_cache()

    # Clean up intermediate Cycle snapshots (winner is safely archived in checkpoints_archive/)
    for p in new_snaps:
        if p.exists():
            try:
                p.unlink()
            except Exception:
                pass
    # Keep a clean slim copy of the new champion in PFSP for subsequent cycles
    if promoted:
        save_slim_ckpt(new_champ_path, CKPT_DIR / f"league_gru_c{cycle_num}_champ.pt")

    # Append concise report to logs/overnight_log.md
    now_s = datetime.now().strftime("%Y-%m-%d %H:%M")
    md = [
        "",
        "---",
        "",
        f"## Overnight Auto Cycle {cycle_num} ({now_s}) — {'NEW #1: ' + new_champ_label if promoted else 'Retained ' + champ_label} (`{best_cand[2]:.1f}%` vs `{prev_mean:.1f}%` Mean)",
        f"- **Multi-Basin Exploiters (`{len(admitted)}/{len(trained_cands)}` admitted vs `{champ_label}`):**",
    ]
    for gl in gate_lines:
        md.append(f"  - `{gl.strip()}`")
    md.append(f"- **Cycle {cycle_num} Benchmark (`64` games/matchup, `ProFarmBot v8.1`, `±15%` s2r):**")
    md.extend(rows_md)
    md.append(f"- **Audit (`{new_champ_label}`):**")
    md.append(f"  - `vs ProFarm8.1`: `{aud_pf}`")
    md.append(f"  - `Mirror`: `{aud_mir}`")
    with open(OVERNIGHT_LOG, "a", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    return new_champ_path, new_champ_label, next_lr, best_cand[2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-cycle", type=int, default=9)
    ap.add_argument("--start-ckpt", type=str, default="checkpoints_archive/v2_boosts_768_e7.pt")
    ap.add_argument("--start-label", type=str, default="Exp7_E6Self")
    ap.add_argument("--until", type=str, default="2026-12-15 11:30", help="Local stop time YYYY-MM-DD HH:MM")
    ap.add_argument("--exp-updates", type=int, default=1800, help="236M max steps per exploiter (early-stops at sustained >=90% WR)")
    ap.add_argument("--main-updates", type=int, default=5310, help="0.96B steps per main cycle (~18 min)")
    ap.add_argument("--lr", type=float, default=5.0e-5)
    args = ap.parse_args()

    deadline = datetime.strptime(args.until, "%Y-%m-%d %H:%M")
    champ_path = (ROOT / args.start_ckpt).resolve()
    champ_label = args.start_label
    lr_main = args.lr
    cycle = args.start_cycle

    log(f"Overnight Boosts-Only 768/512 Orchestrator started! Start=Cycle {cycle}, Seed={champ_label} ({champ_path.name}), Until={deadline}")
    history = []

    while datetime.now() < deadline:
        mins_left = (deadline - datetime.now()).total_seconds() / 60.0
        if mins_left < 25.0:
            log(f"Less than 25m until {deadline} ({mins_left:.1f}m left); stopping cleanly!")
            break
        try:
            champ_path, champ_label, lr_main, mean_wr = run_cycle(
                cycle, champ_path, champ_label, deadline, lr_main, args.exp_updates, args.main_updates
            )
            history.append({"cycle": cycle, "champ": champ_label, "ckpt": str(champ_path), "mean_wr": round(mean_wr, 2), "time": datetime.now().isoformat()})
            STATE_FILE.write_text(json.dumps({"current_cycle": cycle, "champ": champ_label, "ckpt": str(champ_path), "lr": lr_main, "history": history}, indent=2), encoding="utf-8")
            cycle += 1
        except Exception as exc:
            log(f"UNHANDLED ERROR in Cycle {cycle}: {exc!r}")
            time.sleep(10)
            cycle += 1

    log(f"=== OVERNIGHT MARATHON COMPLETE at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ===")
    log(f"Final Champion: {champ_label} ({champ_path})")
    log(f"Cycles completed: {len(history)}")


if __name__ == "__main__":
    main()
