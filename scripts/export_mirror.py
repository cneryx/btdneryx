"""
Exports an AI-vs-AI self-play replay using `btdb_env.VecOffsideEnv.export_selfplay_replay`
and prints a concise competitive summary (round reached, towers, farms, eco, boosts, spikes,
and key round-by-round snapshots) so we can audit real gameplay quality.

Usage:
  .venv/Scripts/python.exe scripts/export_mirror.py --p0 checkpoints/latest_gru.pt --out replays/mirror_cycle1.json --start-round 1
"""

import argparse
import json
from collections import Counter
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "rl"))
import btdb_env
from train_ppo import OffsideDFAGruPolicy


def load_policy(path: Path, obs_dim: int, num_actions: int, device: torch.device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    sd = ckpt["model"]
    hidden = sd["encoder.0.weight"].shape[0]
    gru_dim = sd["actor.weight"].shape[1]
    pol = OffsideDFAGruPolicy(obs_dim, num_actions, hidden=hidden, gru_dim=gru_dim).to(device)
    pol.load_state_dict(sd)
    pol.eval()
    return pol, ckpt.get("update", 0)


def summarize_replay(path: Path):
    data = json.loads(path.read_text(encoding="utf-8"))
    frames = data["frames"]
    pnames = data.get("player_names", ["P0", "P1"])
    print(f"Replay: {path} | frames={len(frames)} | winner={data.get('winner')} | P0={pnames[0]} vs P1={pnames[1]}")

    seen_rounds = set()
    checkpoints = []
    for f in frames:
        r = f["round"]
        if r not in seen_rounds:
            seen_rounds.add(r)
            checkpoints.append(f)
    if frames and frames[-1] is not checkpoints[-1]:
        checkpoints.append(frames[-1])

    def fmt_towers(towers):
        c = Counter()
        for t in towers:
            k = t["kind"][0]  # D/B/M
            c[f"{k}({t['path1']}-{t['path2']})"] += 1
        return ", ".join(f"{v}x{k}" for k, v in sorted(c.items())) or "none"

    for f in checkpoints:
        p0, p1 = f["players"][0], f["players"][1]
        print(
            f"  R{f['round']:02d} t={f['time_s']:5.1f}s | "
            f"P0: {p0['lives']:3d}hp ${p0['cash']:6.0f} eco={p0['eco']:4.0f} "
            f"TB={p0['tower_boosts_left']} BB={p0['bloon_boosts_left']} SP={p0['spikes_left']} [{fmt_towers(p0['towers'])}]"
        )
        print(
            f"             | "
            f"P1: {p1['lives']:3d}hp ${p1['cash']:6.0f} eco={p1['eco']:4.0f} "
            f"TB={p1['tower_boosts_left']} BB={p1['bloon_boosts_left']} SP={p1['spikes_left']} [{fmt_towers(p1['towers'])}]"
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p0", type=str, default="checkpoints/latest_gru.pt")
    ap.add_argument("--p1", type=str, default="")
    ap.add_argument("--out", type=str, default="replays/mirror_latest.json")
    ap.add_argument("--start-round", type=int, default=1)
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--data-dir", type=str, default="data")
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()

    if args.summarize_only:
        summarize_replay(Path(args.out))
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = btdb_env.VecOffsideEnv(data_dir=args.data_dir, num_envs=1, frame_skip=15, max_ticks=36000)
    p0_path = Path(args.p0)
    p1_path = Path(args.p1) if args.p1 else p0_path
    p0, u0 = load_policy(p0_path, env.obs_dim, env.num_actions, device)
    p1, u1 = load_policy(p1_path, env.obs_dim, env.num_actions, device)

    hx0 = [p0.init_hidden(1, device)]
    hx1 = [p1.init_hidden(1, device)]

    @torch.no_grad()
    def make_fn(pol, hx_box):
        def fn(obs_np, mask_np):
            o = torch.from_numpy(obs_np).unsqueeze(0).to(device)
            m = torch.from_numpy(mask_np).unsqueeze(0).to(device)
            a, _, _, nh = pol.act(o, m, hx_box[0], deterministic=args.deterministic)
            hx_box[0] = nh
            return int(a.item())
        return fn

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rnd, l0, l1, win = env.export_selfplay_replay(
        make_fn(p0, hx0),
        make_fn(p1, hx1),
        str(out_path),
        args.start_round,
        f"{p0_path.stem}(u{u0})",
        f"{p1_path.stem}(u{u1})",
    )
    print(f"Exported mirror replay -> {out_path} (R{rnd}, P0={l0}hp, P1={l1}hp, winner={win})")
    summarize_replay(out_path)


if __name__ == "__main__":
    main()
