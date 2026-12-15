"""
Multi-checkpoint Round-Robin Elo Tournament for BTDB1 Offside DFA.

Evaluates a list of checkpoints (plus MacroBot and AgroBot baselines) in full Round-1 matches
(both sides swapped for fairness) and fits Bradley-Terry Elo ratings anchored at MacroBot = 1000.

Usage:
  .venv/Scripts/python.exe scripts/elo_tournament.py --ckpts checkpoints/league_gru_u00500.pt checkpoints/latest_gru.pt --games 24
"""

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "rl"))
import btdb_env
from eval_league import load_policy, play_batch


def fit_elo(names: list[str], wins: np.ndarray, totals: np.ndarray, anchor_idx: int = 0, anchor_elo: float = 1000.0):
    """Iterative Bradley-Terry maximum-likelihood Elo solver with mild Laplace regularization."""
    n = len(names)
    ratings = np.full(n, anchor_elo, dtype=np.float64)
    scale = math.log(10.0) / 400.0

    for _ in range(400):
        grad = np.zeros(n, dtype=np.float64)
        hess = np.zeros(n, dtype=np.float64)
        for i in range(n):
            for j in range(n):
                if i == j or totals[i, j] <= 0:
                    continue
                t = totals[i, j]
                w = wins[i, j]
                p = 1.0 / (1.0 + math.exp(-scale * (ratings[i] - ratings[j])))
                grad[i] += (w - t * p) * scale
                hess[i] += t * p * (1.0 - p) * scale * scale
        # Weak prior toward anchor to keep undefeated/zero-win models finite
        prior_w = 1e-4
        grad -= prior_w * (ratings - anchor_elo)
        hess += prior_w
        step = np.clip(grad / np.maximum(hess, 1e-9), -50.0, 50.0)
        ratings += step
        ratings -= (ratings[anchor_idx] - anchor_elo)
    return ratings


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--games", type=int, default=24, help="Games per matchup (split evenly across sides)")
    ap.add_argument("--data-dir", type=str, default="data")
    ap.add_argument("--out-json", type=str, default="")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tmp = btdb_env.VecOffsideEnv(data_dir=args.data_dir, num_envs=1)
    obs_dim, num_actions = tmp.obs_dim, tmp.num_actions
    del tmp

    entries = [
        ("MacroBot", None, 1),
        ("AgroBot", None, 2),
        ("ProFarmBot_v6", None, 5),
    ]
    for p_str in args.ckpts:
        p = Path(p_str)
        if not p.exists():
            continue
        pol, upd = load_policy(p, obs_dim, num_actions, device)
        entries.append((f"{p.stem}(u{upd})", pol, 0))

    n = len(entries)
    names = [e[0] for e in entries]
    wins = np.zeros((n, n), dtype=np.float64)
    totals = np.zeros((n, n), dtype=np.float64)
    avg_rounds = np.zeros((n, n), dtype=np.float64)

    half = max(4, args.games // 2)
    print(f"=== Offside DFA Round-Robin Elo Tournament ({n} agents, {args.games} R1 games/pair) ===")

    for i in range(n):
        for j in range(i + 1, n):
            name_i, pol_i, mode_i = entries[i]
            name_j, pol_j, mode_j = entries[j]
            if pol_i is None and pol_j is None:
                continue  # Skip bot-vs-bot (not supported directly by VecOffsideEnv without wrapper)

            if pol_i is not None and pol_j is None:
                res = play_batch(pol_i, None, mode_j, args.games, device, args.data_dir)
                w_ij = (res["win_rate"] / 100.0) * args.games
                wins[i, j] += w_ij
                wins[j, i] += args.games - w_ij
                totals[i, j] += args.games
                totals[j, i] += args.games
                avg_rounds[i, j] = avg_rounds[j, i] = res["avg_round"]
            elif pol_i is None and pol_j is not None:
                res = play_batch(pol_j, None, mode_i, args.games, device, args.data_dir)
                w_ji = (res["win_rate"] / 100.0) * args.games
                wins[j, i] += w_ji
                wins[i, j] += args.games - w_ji
                totals[i, j] += args.games
                totals[j, i] += args.games
                avg_rounds[i, j] = avg_rounds[j, i] = res["avg_round"]
            else:
                # Play both sides swapped for exact symmetry
                r1 = play_batch(pol_i, pol_j, 0, half, device, args.data_dir)
                r2 = play_batch(pol_j, pol_i, 0, half, device, args.data_dir)
                w_ij = (r1["win_rate"] / 100.0) * half + (1.0 - r2["win_rate"] / 100.0) * half
                tot = 2 * half
                wins[i, j] += w_ij
                wins[j, i] += tot - w_ij
                totals[i, j] += tot
                totals[j, i] += tot
                avg_rounds[i, j] = avg_rounds[j, i] = 0.5 * (r1["avg_round"] + r2["avg_round"])

            wr = 100.0 * wins[i, j] / max(1.0, totals[i, j])
            print(f"  {name_i:24s} vs {name_j:24s} | {wr:5.1f}% | avgR={avg_rounds[i, j]:4.1f}")

    elos = fit_elo(names, wins, totals, anchor_idx=0, anchor_elo=1000.0)
    order = np.argsort(-elos)
    print("\n--- Elo Leaderboard (MacroBot = 1000) ---")
    board = []
    for rank, idx in enumerate(order, 1):
        tot_w = float(wins[idx].sum())
        tot_g = float(totals[idx].sum())
        overall_wr = 100.0 * tot_w / max(1.0, tot_g)
        print(f"  #{rank:2d}  {names[idx]:26s} | Elo={elos[idx]:7.1f} | Overall WR={overall_wr:5.1f}% ({tot_w:.1f}/{tot_g:.0f})")
        board.append({"rank": rank, "name": names[idx], "elo": round(float(elos[idx]), 1), "win_rate": round(overall_wr, 1)})

    if args.out_json:
        Path(args.out_json).write_text(json.dumps({"leaderboard": board}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
