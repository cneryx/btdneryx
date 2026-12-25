"""
Part 1 Diagnostic Ablation: v4_champ_v3 vs v4_champ_v2 Ace-Churn / Hold-Time / Greedy Analysis.

Runs mirror-balanced N=400 H2H between `v3` and `v2` across:
  1. Baseline Stochastic (`greedy=False`, no hold-time mask)
  2. Deterministic Greedy (`greedy=True`, no hold-time mask)
  3. Min-Hold-Time on `SellAce` only (`T_hold = 2.5s`, stochastic)
  4. Min-Hold-Time on `SellAce + SellFarm` (`T_hold = 2.5s`, stochastic)

Logs exact Wilson 95% CI, P0/P1 seat skew, Avg Round, per-player tower placement/upgrade/sell
telemetry, and exact hold-time distributions (`<0.5s`, `<1.0s`, `<2.0s`, `<5.0s`, `>=5.0s`)
for sold Aces and Farms.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import btdb_env
from rl.train_spatial import (
    OBS_GLOBAL_DIM,
    SPATIAL_NUM_TYPES,
    V4_OBS_DIM,
    V4_P1_COMPACT_DIM,
    _make_bit_masks_64,
    _make_v4_swap_cols,
    reconstruct_v4_p1_from_compact,
    act_spatial_batch,
    apply_sim2real_obs_mask,
    build_sim2real_obs_mask,
    load_spatial_model,
)
from scripts.eval_spatial_scoreboard import wilson_ci

TICK_HZ = 20.0

# Spatial action type IDs (matches scripts/eval_spatial_scoreboard.py::SPATIAL_ACTION_NAMES)
ACT_PLACE_DART = 1
ACT_PLACE_FARM = 2
ACT_PLACE_ACE = 3
ACT_UPG_FARM_P1 = 6
ACT_UPG_FARM_P2 = 7
ACT_UPG_ACE_P1 = 8
ACT_UPG_ACE_P2 = 9
ACT_SELL_FARM = 10
ACT_SELL_DART = 11
ACT_ACT_GZ = 15
ACT_SELL_ACE = 43


def _pick_cheapest_idx(towers: List[List[int]]) -> int:
    """Return index of tower with lowest upgrade tier (ties broken by earliest placed, matching Rust min_by)."""
    best_i = 0
    best_tier = towers[0][1]
    for i in range(1, len(towers)):
        if towers[i][1] < best_tier:
            best_tier = towers[i][1]
            best_i = i
    return best_i


def _summarize_hold_times(times_s: List[float]) -> Dict[str, Any]:
    n = len(times_s)
    if n == 0:
        return {
            "count": 0,
            "lt_0_5s": 0,
            "lt_1_0s": 0,
            "lt_2_0s": 0,
            "lt_5_0s": 0,
            "ge_5_0s": 0,
            "pct_lt_0_5s": 0.0,
            "pct_lt_1_0s": 0.0,
            "pct_lt_2_0s": 0.0,
            "pct_lt_5_0s": 0.0,
            "mean_s": 0.0,
            "median_s": 0.0,
        }
    arr = np.asarray(times_s, dtype=np.float64)
    c_05 = int(np.sum(arr < 0.5))
    c_10 = int(np.sum(arr < 1.0))
    c_20 = int(np.sum(arr < 2.0))
    c_50 = int(np.sum(arr < 5.0))
    c_ge50 = int(np.sum(arr >= 5.0))
    return {
        "count": n,
        "lt_0_5s": c_05,
        "lt_1_0s": c_10,
        "lt_2_0s": c_20,
        "lt_5_0s": c_50,
        "ge_5_0s": c_ge50,
        "pct_lt_0_5s": round(100.0 * c_05 / n, 1),
        "pct_lt_1_0s": round(100.0 * c_10 / n, 1),
        "pct_lt_2_0s": round(100.0 * c_20 / n, 1),
        "pct_lt_5_0s": round(100.0 * c_50 / n, 1),
        "mean_s": round(float(np.mean(arr)), 2),
        "median_s": round(float(np.median(arr)), 2),
    }


@torch.no_grad()
def _run_half(
    m_p0: Any,
    m_p1: Any,
    s2r_p0: Optional[torch.Tensor],
    s2r_p1: Optional[torch.Tensor],
    v3_is_p0: bool,
    n_games: int,
    data_dir: str,
    map_paths: List[str],
    frame_skip: int,
    max_ticks: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    seed: int,
    greedy: bool = False,
    hold_ace_s: float = 0.0,
    hold_farm_s: float = 0.0,
) -> Dict[str, Any]:
    step_dt_s = float(frame_skip) / TICK_HZ
    env = btdb_env.VecOffsideEnv(
        data_dir, n_games, frame_skip, max_ticks, 0, 0.0, False, map_paths, 0, True, False, seed
    )
    sp_table = torch.from_numpy(env.map_spatial_table()).to(device, dtype=amp_dtype)
    k0 = m_p0.encode_coarse_table(sp_table)
    k1 = m_p1.encode_coarse_table(sp_table)
    bm64 = _make_bit_masks_64(device)
    swap_cols = _make_v4_swap_cols(device)

    obs0 = np.empty((n_games, V4_OBS_DIM), dtype=np.uint16)
    tm0 = np.empty((n_games, SPATIAL_NUM_TYPES), dtype=np.bool_)
    obs1_c = np.empty((n_games, V4_P1_COMPACT_DIM), dtype=np.uint16)
    tm1 = np.empty((n_games, SPATIAL_NUM_TYPES), dtype=np.bool_)
    mids = np.empty((n_games,), dtype=np.int64)
    rew = np.empty((n_games,), dtype=np.float32)
    done = np.empty((n_games,), dtype=np.float32)
    rnd = np.empty((n_games,), dtype=np.int32)
    win = np.empty((n_games,), dtype=np.int32)

    env.reset_spatial_into_bf16(obs0, tm0, None, obs_p1=obs1_c, type_mask_p1=tm1, map_ids=mids)
    h0 = m_p0.init_hidden(n_games, device, dtype=amp_dtype)
    h1 = m_p1.init_hidden(n_games, device, dtype=amp_dtype)
    o1_full = torch.empty((n_games, V4_OBS_DIM), dtype=amp_dtype, device=device)

    finished = np.zeros(n_games, dtype=bool)
    # Per-env, per-seat tower lists: each element is [placed_step, upgrade_tier]
    aces: List[List[List[List[int]]]] = [[[], []] for _ in range(n_games)]
    farms: List[List[List[List[int]]]] = [[[], []] for _ in range(n_games)]

    # Telemetry indexed by player identity: 0 = v3, 1 = v2
    act_counts = np.zeros((2, SPATIAL_NUM_TYPES), dtype=np.int64)
    ace_hold_times: List[List[float]] = [[], []]
    farm_hold_times: List[List[float]] = [[], []]
    masked_sell_ace = [0, 0]
    masked_sell_farm = [0, 0]

    v3_wins = 0
    draws = 0
    v2_wins = 0
    rounds_all: List[int] = []

    seat_to_id = (0, 1) if v3_is_p0 else (1, 0)
    max_steps = (max_ticks // frame_skip) + 10

    for step in range(max_steps):
        if finished.all():
            break

        # Apply optional min-hold-time mask to SellAce / SellFarm BEFORE policy sampling
        if hold_ace_s > 0.0 or hold_farm_s > 0.0:
            for i in range(n_games):
                if finished[i]:
                    continue
                for seat, tm_arr in ((0, tm0), (1, tm1)):
                    pid = seat_to_id[seat]
                    if hold_ace_s > 0.0 and tm_arr[i, ACT_SELL_ACE] and aces[i][seat]:
                        ci = _pick_cheapest_idx(aces[i][seat])
                        age_s = (step - aces[i][seat][ci][0]) * step_dt_s
                        if age_s < hold_ace_s:
                            tm_arr[i, ACT_SELL_ACE] = False
                            masked_sell_ace[pid] += 1
                    if hold_farm_s > 0.0 and tm_arr[i, ACT_SELL_FARM] and farms[i][seat]:
                        ci = _pick_cheapest_idx(farms[i][seat])
                        age_s = (step - farms[i][seat][ci][0]) * step_dt_s
                        if age_s < hold_farm_s:
                            tm_arr[i, ACT_SELL_FARM] = False
                            masked_sell_farm[pid] += 1

        o0_raw = torch.from_numpy(obs0).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
        o1_g28 = torch.from_numpy(obs1_c).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
        reconstruct_v4_p1_from_compact(o0_raw, o1_g28, swap_cols, out=o1_full)

        o0_a = apply_sim2real_obs_mask(o0_raw, s2r_p0) if s2r_p0 is not None else o0_raw
        o1_a = apply_sim2real_obs_mask(o1_full, s2r_p1) if s2r_p1 is not None else o1_full
        tm0_g = torch.from_numpy(tm0).to(device, non_blocking=True)
        tm1_g = torch.from_numpy(tm1).to(device, non_blocking=True)
        mi_g = torch.from_numpy(mids).to(device, non_blocking=True)

        at0, ac0, af0, _, _, _, _, _, h0, _, _ = act_spatial_batch(
            m_p0, env, 0, None, o0_a, tm0_g, None, mi_g, k0, h0, bm64, greedy=greedy, amp_dtype=amp_dtype
        )
        at1, ac1, af1, _, _, _, _, _, h1, _, _ = act_spatial_batch(
            m_p1, env, 1, None, o1_a, tm1_g, None, mi_g, k1, h1, bm64, greedy=greedy, amp_dtype=amp_dtype
        )

        # Update tower-lifetime tracking & action counts for active games
        active_idx = np.flatnonzero(~finished)
        for i in active_idx:
            for seat, a_val in ((0, int(at0[i])), (1, int(at1[i]))):
                pid = seat_to_id[seat]
                act_counts[pid, a_val] += 1
                if a_val == ACT_PLACE_ACE:
                    aces[i][seat].append([step, 0])
                elif a_val in (ACT_UPG_ACE_P1, ACT_UPG_ACE_P2):
                    if aces[i][seat]:
                        ci = _pick_cheapest_idx(aces[i][seat])
                        aces[i][seat][ci][1] += 1
                elif a_val == ACT_SELL_ACE:
                    if aces[i][seat]:
                        ci = _pick_cheapest_idx(aces[i][seat])
                        placed_step, _ = aces[i][seat].pop(ci)
                        ace_hold_times[pid].append((step - placed_step) * step_dt_s)
                elif a_val == ACT_PLACE_FARM:
                    farms[i][seat].append([step, 0])
                elif a_val in (ACT_UPG_FARM_P1, ACT_UPG_FARM_P2):
                    if farms[i][seat]:
                        ci = _pick_cheapest_idx(farms[i][seat])
                        farms[i][seat][ci][1] += 1
                elif a_val == ACT_SELL_FARM:
                    if farms[i][seat]:
                        ci = _pick_cheapest_idx(farms[i][seat])
                        placed_step, _ = farms[i][seat].pop(ci)
                        farm_hold_times[pid].append((step - placed_step) * step_dt_s)

        env.step_spatial_into_bf16(
            at0, ac0, af0, at1, ac1, af1,
            obs0, tm0, None, rew, done, rnd, win,
            obs_p1=obs1_c, type_mask_p1=tm1, map_ids=mids,
        )

        just_done = (done > 0.5) & (~finished)
        if just_done.any():
            for i in np.flatnonzero(just_done):
                finished[i] = True
                w_p0 = int(win[i])
                v3_res = w_p0 if v3_is_p0 else -w_p0
                rounds_all.append(int(rnd[i]))
                if v3_res > 0:
                    v3_wins += 1
                elif v3_res < 0:
                    v2_wins += 1
                else:
                    draws += 1
            d_gpu = torch.from_numpy(done > 0.5).to(device)
            h0[:, d_gpu, :] = 0.0
            h1[:, d_gpu, :] = 0.0

    return {
        "v3_wins": v3_wins,
        "draws": draws,
        "v2_wins": v2_wins,
        "completed": v3_wins + draws + v2_wins,
        "rounds": rounds_all,
        "act_counts": act_counts,
        "ace_hold_times": ace_hold_times,
        "farm_hold_times": farm_hold_times,
        "masked_sell_ace": masked_sell_ace,
        "masked_sell_farm": masked_sell_farm,
    }


def _run_condition(
    name: str,
    m_v3: Any,
    m_v2: Any,
    s_v3: Optional[torch.Tensor],
    s_v2: Optional[torch.Tensor],
    n_games: int,
    data_dir: str,
    map_paths: List[str],
    frame_skip: int,
    max_ticks: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    seed: int,
    greedy: bool = False,
    hold_ace_s: float = 0.0,
    hold_farm_s: float = 0.0,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    half_n = n_games // 2
    r0 = _run_half(
        m_v3, m_v2, s_v3, s_v2, True, half_n,
        data_dir, map_paths, frame_skip, max_ticks, device, amp_dtype, seed,
        greedy=greedy, hold_ace_s=hold_ace_s, hold_farm_s=hold_farm_s,
    )
    r1 = _run_half(
        m_v2, m_v3, s_v2, s_v3, False, n_games - half_n,
        data_dir, map_paths, frame_skip, max_ticks, device, amp_dtype, seed + 505,
        greedy=greedy, hold_ace_s=hold_ace_s, hold_farm_s=hold_farm_s,
    )

    v3_w = r0["v3_wins"] + r1["v3_wins"]
    dr = r0["draws"] + r1["draws"]
    v2_w = r0["v2_wins"] + r1["v2_wins"]
    comp = v3_w + dr + v2_w
    wr, lo, hi = wilson_ci(v3_w + 0.5 * dr, comp)
    p0_wr = 100.0 * (r0["v3_wins"] + 0.5 * r0["draws"]) / max(r0["completed"], 1)
    p1_wr = 100.0 * (r1["v3_wins"] + 0.5 * r1["draws"]) / max(r1["completed"], 1)
    rounds = r0["rounds"] + r1["rounds"]
    acts = r0["act_counts"] + r1["act_counts"]

    def _player_stats(pid: int) -> Dict[str, Any]:
        c = max(comp, 1)
        ah = r0["ace_hold_times"][pid] + r1["ace_hold_times"][pid]
        fh = r0["farm_hold_times"][pid] + r1["farm_hold_times"][pid]
        return {
            "farms_placed_pg": round(float(acts[pid, ACT_PLACE_FARM]) / c, 2),
            "farms_sold_pg": round(float(acts[pid, ACT_SELL_FARM]) / c, 2),
            "upg_farm_p1_pg": round(float(acts[pid, ACT_UPG_FARM_P1]) / c, 2),
            "upg_farm_p2_pg": round(float(acts[pid, ACT_UPG_FARM_P2]) / c, 2),
            "aces_placed_pg": round(float(acts[pid, ACT_PLACE_ACE]) / c, 2),
            "aces_sold_pg": round(float(acts[pid, ACT_SELL_ACE]) / c, 2),
            "upg_ace_p1_pg": round(float(acts[pid, ACT_UPG_ACE_P1]) / c, 2),
            "upg_ace_p2_pg": round(float(acts[pid, ACT_UPG_ACE_P2]) / c, 2),
            "act_gz_pg": round(float(acts[pid, ACT_ACT_GZ]) / c, 2),
            "darts_placed_pg": round(float(acts[pid, ACT_PLACE_DART]) / c, 2),
            "darts_sold_pg": round(float(acts[pid, ACT_SELL_DART]) / c, 2),
            "masked_sell_ace_pg": round(float(r0["masked_sell_ace"][pid] + r1["masked_sell_ace"][pid]) / c, 2),
            "masked_sell_farm_pg": round(float(r0["masked_sell_farm"][pid] + r1["masked_sell_farm"][pid]) / c, 2),
            "ace_hold": _summarize_hold_times(ah),
            "farm_hold": _summarize_hold_times(fh),
        }

    out = {
        "name": name,
        "greedy": greedy,
        "hold_ace_s": hold_ace_s,
        "hold_farm_s": hold_farm_s,
        "completed": comp,
        "v3_wins": v3_w,
        "draws": dr,
        "v2_wins": v2_w,
        "v3_wr_pct": round(100.0 * wr, 2),
        "ci_lo_pct": round(100.0 * lo, 2),
        "ci_hi_pct": round(100.0 * hi, 2),
        "v3_p0_wr_pct": round(p0_wr, 2),
        "v3_p1_wr_pct": round(p1_wr, 2),
        "p0_p1_skew_pp": round(p0_wr - p1_wr, 2),
        "avg_round": round(float(np.mean(rounds)), 2) if rounds else 0.0,
        "v3": _player_stats(0),
        "v2": _player_stats(1),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    print(
        f"[{name}] v3 WR={out['v3_wr_pct']:.1f}% [{out['ci_lo_pct']:.1f}%, {out['ci_hi_pct']:.1f}%] "
        f"(P0={out['v3_p0_wr_pct']:.1f}% / P1={out['v3_p1_wr_pct']:.1f}%, AvgR={out['avg_round']:.1f}) | "
        f"v3 Aces={out['v3']['aces_placed_pg']:.2f}/{out['v3']['aces_sold_pg']:.2f} "
        f"(<1s={out['v3']['ace_hold']['pct_lt_1_0s']:.0f}%, <2s={out['v3']['ace_hold']['pct_lt_2_0s']:.0f}%) | "
        f"v2 Aces={out['v2']['aces_placed_pg']:.2f}/{out['v2']['aces_sold_pg']:.2f} | {out['elapsed_s']:.1f}s",
        flush=True,
    )
    return out


def _render_markdown(payload: Dict[str, Any]) -> str:
    lines = [
        "# v4_champ_v3 vs v4_champ_v2 Ace-Churn & Hold-Time Ablation",
        "",
        f"- **v3**: `{payload['v3_ckpt']}`",
        f"- **v2**: `{payload['v2_ckpt']}`",
        f"- **sim_hash**: `{payload['sim_hash']}` | **games/cond**: `{payload['games']}` (mirror-balanced) | **sim2real**: `{payload['sim2real']}`",
        "",
        "## Win Rate Summary",
        "",
        "| Condition | v3 WR% [95% CI] | W-D-L | P0 / P1 WR% (Skew) | Avg R | v3 Aces P/S | v2 Aces P/S | v3 Farms P/S | v2 Farms P/S |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for c in payload["conditions"]:
        v3 = c["v3"]
        v2 = c["v2"]
        lines.append(
            f"| `{c['name']}` | **{c['v3_wr_pct']:.1f}%** [{c['ci_lo_pct']:.1f}%, {c['ci_hi_pct']:.1f}%] | "
            f"{c['v3_wins']}-{c['draws']}-{c['v2_wins']} | "
            f"{c['v3_p0_wr_pct']:.1f}% / {c['v3_p1_wr_pct']:.1f}% ({c['p0_p1_skew_pp']:+.1f}pp) | "
            f"{c['avg_round']:.2f} | "
            f"{v3['aces_placed_pg']:.2f} / {v3['aces_sold_pg']:.2f} | "
            f"{v2['aces_placed_pg']:.2f} / {v2['aces_sold_pg']:.2f} | "
            f"{v3['farms_placed_pg']:.2f} / {v3['farms_sold_pg']:.2f} | "
            f"{v2['farms_placed_pg']:.2f} / {v2['farms_sold_pg']:.2f} |"
        )

    lines += [
        "",
        "## Per-Player Tower Upgrades & Hold-Time Distributions",
        "",
        "| Condition | Player | UpgFarmP1 | UpgAceP1 / P2 | Sold Aces (n) | Ace <0.5s | Ace <1.0s | Ace <2.0s | Ace <5.0s | Ace Med(s) | Sold Farms (n) | Farm <1.0s | Farm <5.0s | Farm Med(s) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for c in payload["conditions"]:
        for label in ("v3", "v2"):
            ps = c[label]
            ah = ps["ace_hold"]
            fh = ps["farm_hold"]
            lines.append(
                f"| `{c['name']}` | **{label}** | {ps['upg_farm_p1_pg']:.2f} | "
                f"{ps['upg_ace_p1_pg']:.2f} / {ps['upg_ace_p2_pg']:.2f} | "
                f"{ah['count']} | {ah['lt_0_5s']} ({ah['pct_lt_0_5s']:.1f}%) | "
                f"{ah['lt_1_0s']} ({ah['pct_lt_1_0s']:.1f}%) | "
                f"{ah['lt_2_0s']} ({ah['pct_lt_2_0s']:.1f}%) | "
                f"{ah['lt_5_0s']} ({ah['pct_lt_5_0s']:.1f}%) | {ah['median_s']:.2f} | "
                f"{fh['count']} | {fh['lt_1_0s']} ({fh['pct_lt_1_0s']:.1f}%) | "
                f"{fh['lt_5_0s']} ({fh['pct_lt_5_0s']:.1f}%) | {fh['median_s']:.2f} |"
            )
    lines.append("")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="v3 vs v2 Ace-churn / hold-time / greedy ablation")
    p.add_argument("--v3", default="checkpoints_gate4/v4_champ_v3/spatial_latest.pt")
    p.add_argument("--v2", default="checkpoints_gate4/v4_champ_v2/spatial_latest.pt")
    p.add_argument("--games", type=int, default=400)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--map-path", default="data/maps/offside.toml")
    p.add_argument("--frame-skip", type=int, default=6)
    p.add_argument("--max-ticks", type=int, default=20000)
    p.add_argument("--seed", type=int, default=777)
    p.add_argument("--sim2real", action="store_true", default=True)
    p.add_argument("--no-sim2real", dest="sim2real", action="store_false")
    p.add_argument("--only-baseline", action="store_true", help="Run only baseline stochastic H2H")
    p.add_argument("--out-md", default="logs/round3_fixes/ablate_v3_vs_v2.md")
    p.add_argument("--out-json", default="logs/round3_fixes/ablate_v3_vs_v2.json")
    args = p.parse_args(argv)

    t_all = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    map_paths = [args.map_path]
    sim_hash_val = str(btdb_env.sim_hash(args.data_dir, map_paths))

    def _load(path_str: str):
        m, ck = load_spatial_model(path_str, device, expected_sim_hash=sim_hash_val)
        m = m.to(device=device, dtype=amp_dtype).eval()
        if device.type == "cuda":
            m.gru.flatten_parameters()
        use_s2r = bool(args.sim2real) or bool(ck.get("sim2real", False))
        s2r = build_sim2real_obs_mask(V4_OBS_DIM, device, amp_dtype) if use_s2r else None
        return m, s2r

    m_v3, s_v3 = _load(args.v3)
    m_v2, s_v2 = _load(args.v2)

    cond_specs = [
        ("baseline_stochastic", False, 0.0, 0.0),
    ]
    if not args.only_baseline:
        cond_specs.extend([
            ("greedy_argmax", True, 0.0, 0.0),
            ("hold_ace_2.5s", False, 2.5, 0.0),
            ("hold_ace_farm_2.5s", False, 2.5, 2.5),
        ])

    results = []
    for cname, is_greedy, h_ace, h_farm in cond_specs:
        res = _run_condition(
            cname, m_v3, m_v2, s_v3, s_v2,
            args.games, args.data_dir, map_paths, args.frame_skip, args.max_ticks,
            device, amp_dtype, args.seed,
            greedy=is_greedy, hold_ace_s=h_ace, hold_farm_s=h_farm,
        )
        results.append(res)

    payload = {
        "v3_ckpt": args.v3,
        "v2_ckpt": args.v2,
        "sim_hash": sim_hash_val,
        "games": args.games,
        "sim2real": bool(args.sim2real),
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
        "conditions": results,
    }

    if args.out_json:
        out_j = Path(args.out_json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if args.out_md:
        out_m = Path(args.out_md)
        out_m.parent.mkdir(parents=True, exist_ok=True)
        out_m.write_text(_render_markdown(payload), encoding="utf-8")

    print(f"[DONE] Saved {args.out_md} and {args.out_json} in {payload['total_elapsed_s']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
