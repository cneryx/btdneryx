"""
Evaluates trained GRU-PPO checkpoints on BTDB1 Offside DFA:
- Head-to-head win rate & Elo against scripted bots (MacroBot, AgroBot) and historical league snapshots.
- Full Round-1 AI-vs-AI mirror diagnostics (round reached, tower counts, eco, power usage, action histogram).

Usage:
  .venv/Scripts/python.exe scripts/eval_league.py --ckpt checkpoints/latest_gru.pt --games 32
"""

import argparse
from collections import Counter
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "rl"))
import btdb_env
from train_ppo import OffsideDFAGruPolicy

ACTION_NAMES = [
    "Noop",
    *[f"PlaceDart_{i}" for i in range(16)],
    "PlaceFarm",
    *[f"PlaceAce_{i}" for i in range(4)],
    "UpgDartP1", "UpgDartP2", "UpgFarmP1", "UpgFarmP2", "UpgAceP1", "UpgAceP2",
    "SellFarm", "SellDart", "CollectBank", "CycleAcePath",
    "ActSMFC", "ActGZ", "TowerBoost", "BloonBoost",
    "Send_GrpRed", "Send_SpcBlue", "Send_GrpBlue", "Send_SpcPink",
    "Send_GrpGreen", "Send_SpcBlack", "Send_GrpYellow", "Send_SpcWhite",
    "Send_GrpPink", "Send_SpcLead", "Send_GrpWhite", "Send_GrpBlack",
    "Send_CamoLead", "Send_GrpZebra", "Send_RegRainbow", "Send_CamoRegRainbow",
    "Send_FCCeram", "Send_MOAB", "Send_FCMOAB", "Send_BFB",
    "Send_FCBFB", "Send_ZOMG", "Send_FCZOMG",
    "SpikesGoal", "SpikesMid",
    "SellAce", "ToggleDartTarget", "Send_GrpRainbow",
]


def load_policy(path: Path, obs_dim: int, num_actions: int, device: torch.device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    sd = ckpt["model"]
    # Auto-infer hidden & gru_dim from checkpoint weights
    hidden = sd["encoder.0.weight"].shape[0]
    gru_dim = sd["actor.weight"].shape[1]
    pol = OffsideDFAGruPolicy(obs_dim, num_actions, hidden=hidden, gru_dim=gru_dim).to(device)
    pol.load_state_dict(sd)
    pol.eval()
    return pol, ckpt.get("update", 0)


@torch.no_grad()
def play_batch(
    p0: OffsideDFAGruPolicy,
    p1: OffsideDFAGruPolicy | None,
    mode: int,
    num_games: int,
    device: torch.device,
    data_dir: str = "data",
    deterministic: bool = False,
):
    env = btdb_env.VecOffsideEnv(
        data_dir=data_dir,
        num_envs=num_games,
        frame_skip=15,
        max_ticks=36000,
        mode=mode,
        shaping_weight=0.0,
        drill_mix=False,  # Always evaluate full Round-1 matches!
    )
    o0, m0, o1, m1 = env.reset()
    hx0 = p0.init_hidden(num_games, device)
    hx1 = p1.init_hidden(num_games, device) if p1 is not None else None
    done_mask = np.zeros(num_games, dtype=bool)
    final_rounds = np.zeros(num_games, dtype=np.int32)
    final_winners = np.zeros(num_games, dtype=np.int32)
    act_counts = Counter()
    dummy_p1 = np.zeros(num_games, dtype=np.int64)

    for _ in range(2500):
        if done_mask.all():
            break
        obs0_t = torch.from_numpy(o0).to(device)
        m0_t = torch.from_numpy(m0).to(device)
        a0, _, _, hx0 = p0.act(obs0_t, m0_t, hx0, deterministic=deterministic)
        a0_np = a0.cpu().numpy()

        for i in range(num_games):
            if not done_mask[i]:
                act_counts[int(a0_np[i])] += 1

        if p1 is not None:
            obs1_t = torch.from_numpy(o1).to(device)
            m1_t = torch.from_numpy(m1).to(device)
            a1, _, _, hx1 = p1.act(obs1_t, m1_t, hx1, deterministic=deterministic)
            a1_np = a1.cpu().numpy()
        else:
            a1_np = dummy_p1

        o0, m0, o1, m1, _r0, _r1, dones, rounds, winners = env.step(a0_np, a1_np)
        newly_done = dones & (~done_mask)
        if newly_done.any():
            final_rounds[newly_done] = rounds[newly_done]
            final_winners[newly_done] = winners[newly_done]
            done_mask |= newly_done

    wins = float(np.sum(final_winners == 1))
    draws = float(np.sum(final_winners == 0))
    wr = 100.0 * (wins + 0.5 * draws) / max(1, num_games)
    return {
        "win_rate": wr,
        "avg_round": float(np.mean(final_rounds)),
        "max_round": int(np.max(final_rounds)),
        "min_round": int(np.min(final_rounds)),
        "act_counts": act_counts,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default="checkpoints/latest_gru.pt")
    ap.add_argument("--opp-ckpt", type=str, default="")
    ap.add_argument("--games", type=int, default=32)
    ap.add_argument("--data-dir", type=str, default="data")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tmp = btdb_env.VecOffsideEnv(data_dir=args.data_dir, num_envs=1)
    obs_dim, num_actions = tmp.obs_dim, tmp.num_actions
    del tmp

    p0, upd = load_policy(Path(args.ckpt), obs_dim, num_actions, device)
    print(f"=== Evaluating {args.ckpt} (upd={upd}, obs={obs_dim}, act={num_actions}) over {args.games} R1 games ===")

    for label, mode in [("vs MacroBot", 1), ("vs AgroBot", 2), ("vs ProFarmBot", 5)]:
        res = play_batch(p0, None, mode, args.games, device, args.data_dir)
        print(
            f"  {label:14s} | win={res['win_rate']:5.1f}% | avgR={res['avg_round']:4.1f} "
            f"(min={res['min_round']}, max={res['max_round']})"
        )

    # Self-play mirror (stochastic) to inspect true mirror round depth & action diversity
    mirror = play_batch(p0, p0, 0, args.games, device, args.data_dir, deterministic=False)
    print(
        f"  {'Self-Mirror':14s} | P0win={mirror['win_rate']:5.1f}% | avgR={mirror['avg_round']:4.1f} "
        f"(min={mirror['min_round']}, max={mirror['max_round']})"
    )

    if args.opp_ckpt and Path(args.opp_ckpt).exists():
        p1, u1 = load_policy(Path(args.opp_ckpt), obs_dim, num_actions, device)
        h2h = play_batch(p0, p1, 0, args.games, device, args.data_dir, deterministic=False)
        print(
            f"  vs u{u1:<10d} | win={h2h['win_rate']:5.1f}% | avgR={h2h['avg_round']:4.1f} "
            f"(min={h2h['min_round']}, max={h2h['max_round']})"
        )

    # Top non-Noop actions in self-mirror
    total_non_noop = sum(v for k, v in mirror["act_counts"].items() if k != 0)
    total_all = sum(mirror["act_counts"].values())
    noop_pct = 100.0 * mirror["act_counts"].get(0, 0) / max(1, total_all)
    print(f"  Mirror action stats: Noop={noop_pct:.1f}% | Top non-Noop actions:")
    top = [(k, v) for k, v in mirror["act_counts"].most_common() if k != 0][:12]
    for k, v in top:
        name = ACTION_NAMES[k] if k < len(ACTION_NAMES) else f"Act_{k}"
        print(f"    {name:20s}: {100.0 * v / max(1, total_non_noop):5.1f}% ({v})")


if __name__ == "__main__":
    main()
