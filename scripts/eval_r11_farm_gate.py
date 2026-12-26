"""
Fast R11 Farm Ladder Gate & Native DfaReferenceBot Mirrored Evaluator (`scripts/eval_r11_farm_gate.py`).

Evaluates V5 checkpoints (unlocked R1->End, eps=0.0, T=1.0, sim2real=True) in TRUE mirrored
games against native Rust `DfaReferenceBot` (mode=26 when V5=P0; `use_dfa_ref=True` P0 bot
via `step_mixed_v4_v5_into_bf16` when V5=P1), reporting:
  - W-D-L, (W+0.5D)/N with paired-seed bootstrap 95% CI
  - AvgR, R18+%, R20+%
  - Farm%, MaxFarms, UpgFarmP1, Max 2-0+, Max 3-0+
  - P(PlaceFarm | legal, R1-R4) across live awake R1-R4 states where PlaceFarm (act 4) is legal
  - actor_type.bias[4] value & rank among all 51 action-type biases
"""

from __future__ import annotations

import argparse
import json
import math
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
from rl.train_v5 import (
    V5_NUM_PTR_TYPES,
    V5_NUM_TYPES,
    V5_OBS_DIM,
    V5_ORACLE_K_DEFAULT,
    _make_bit_masks_16,
    _make_bit_masks_24,
    _make_bit_masks_64,
    act_v5_batch,
    apply_sim2real_obs_mask,
    build_sim2real_obs_mask,
)
from scripts.eval_v5_scoreboard import _load_v5_for_eval

OWN_TOWERS_START = 220
OWN_TOWERS_END = 508
NUM_TOWER_SLOTS = 24
TOWER_FEAT_DIM = 12


def paired_bootstrap_ci(
    p0_scores: Sequence[float],
    p1_scores: Sequence[float],
    n_boot: int = 5000,
    seed: int = 202611,
) -> Tuple[float, float]:
    s0 = np.asarray(p0_scores, dtype=np.float64)
    s1 = np.asarray(p1_scores, dtype=np.float64)
    n = min(s0.size, s1.size)
    if n == 0:
        return 0.0, 1.0
    pair_means = 0.5 * (s0[:n] + s1[:n])
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_boot), n))
    boot_means = pair_means[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return float(lo), float(hi)


def inspect_place_farm_bias(model: Any) -> Dict[str, Any]:
    bias = model.actor_type.bias.detach().float().cpu().numpy()
    val = float(bias[4])
    # Rank 1 = highest bias, rank N = lowest bias
    rank = int(np.sum(bias > val)) + 1
    return {
        "bias_place_farm": round(val, 5),
        "rank_place_farm": rank,
        "num_types": int(bias.size),
        "bias_min": round(float(bias.min()), 5),
        "bias_max": round(float(bias.max()), 5),
    }


def _run_half_vs_dfa_ref(
    *,
    model: Any,
    meta: Dict[str, Any],
    v5_seat: int,
    map_path: str,
    n_games: int,
    batch_size: int,
    data_dir: str,
    frame_skip: int,
    max_ticks: int,
    seed: int,
    sim2real: bool,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> Dict[str, Any]:
    """
    Runs `n_games` games on `map_path` with V5 on `v5_seat` (0 or 1) vs native Rust DfaReferenceBot.
    """
    eff_batch = min(int(batch_size), int(n_games))
    place_mode = str(meta["spatial_arch"])
    forbid_farm = bool(meta.get("forbid_farm", False))
    disable_reserve = bool(meta.get("disable_reserve", False))
    wait1_only = bool(meta.get("wait1_only", False))
    has_ep_locked = bool(getattr(model, "has_ep_locked_feature", False))

    p1_mode = 26 if v5_seat == 0 else 0
    env = btdb_env.VecOffsideEnv(
        data_dir, eff_batch, frame_skip, max_ticks, p1_mode, 0.0, False, [map_path], 0, True, False, int(seed)
    )
    if disable_reserve:
        env.set_disable_reserve(True)
    if wait1_only:
        env.set_wait1_only(True)

    bit_masks_64 = _make_bit_masks_64(device)
    bit_masks_24 = _make_bit_masks_24(device)
    bit_masks_16 = _make_bit_masks_16(device)
    s2r_mask = build_sim2real_obs_mask(V5_OBS_DIM, device, amp_dtype) if sim2real else None

    with torch.no_grad():
        if place_mode == "oracle_ptr":
            cf_np, cxy_np = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
            oracle_keys = model.encode_oracle_static_keys(torch.from_numpy(cf_np).to(device, dtype=amp_dtype))
            cand_xy_g = torch.from_numpy(cxy_np).to(device, dtype=torch.float32)
            static_grid = None
        else:
            oracle_keys = cand_xy_g = None
            static_grid = model.build_static_map_grid(torch.from_numpy(env.map_spatial_table()).to(device, dtype=amp_dtype))

    obs0 = np.empty((eff_batch, V5_OBS_DIM), dtype=np.uint16)
    tm0 = np.empty((eff_batch, V5_NUM_TYPES), dtype=np.bool_)
    pm0 = np.empty((eff_batch, V5_NUM_PTR_TYPES), dtype=np.uint32)
    cand0 = np.empty((eff_batch, 3, 2), dtype=np.uint64) if place_mode == "oracle_ptr" else None
    cb0 = np.empty((eff_batch, 3, int(btdb_env.SPATIAL_WORDS)), dtype=np.uint64) if place_mode != "oracle_ptr" else None

    obs1 = np.empty((eff_batch, V5_OBS_DIM), dtype=np.uint16) if v5_seat == 1 else None
    tm1 = np.empty((eff_batch, V5_NUM_TYPES), dtype=np.bool_) if v5_seat == 1 else None
    pm1 = np.empty((eff_batch, V5_NUM_PTR_TYPES), dtype=np.uint32) if v5_seat == 1 else None
    cand1 = (np.empty((eff_batch, 3, 2), dtype=np.uint64) if (v5_seat == 1 and place_mode == "oracle_ptr") else None)
    cb1 = (np.empty((eff_batch, 3, int(btdb_env.SPATIAL_WORDS)), dtype=np.uint64) if (v5_seat == 1 and place_mode != "oracle_ptr") else None)

    rew = np.empty((eff_batch,), dtype=np.float32)
    done = np.empty((eff_batch,), dtype=np.float32)
    rnd = np.empty((eff_batch,), dtype=np.int32)
    win = np.empty((eff_batch,), dtype=np.int32)
    aw0 = np.ones((eff_batch,), dtype=np.uint8)
    aw1 = np.ones((eff_batch,), dtype=np.uint8)
    dt_np = np.ones((eff_batch,), dtype=np.uint8)
    mids = np.zeros((eff_batch,), dtype=np.int64)

    stat_keys = ("max_farms", "upg_farm_p1", "max_20", "max_30", "farm_places")
    game_scores: List[float] = []
    rounds_list: List[int] = []
    game_stats: Dict[str, List[float]] = {k: [] for k in stat_keys}
    wins = draws = losses = 0

    pf_prob_sum = 0.0
    pf_legal_cnt = 0
    pf_chosen_cnt = 0

    max_steps = (max_ticks // max(frame_skip, 1)) + 16
    remaining = int(n_games)

    with torch.no_grad():
        while remaining > 0:
            take = min(eff_batch, remaining)
            env.reset_v5_into_bf16(
                obs0, tm0, pm0,
                place_mode=place_mode,
                cand_bits_p0=cand0, coarse_bits_p0=cb0,
                obs_p1=obs1, type_mask_p1=tm1, ptr_mask_p1=pm1,
                cand_bits_p1=cand1, coarse_bits_p1=cb1,
                map_ids=mids,
            )
            aw0.fill(1)
            aw1.fill(1)
            rnd.fill(1)
            h = model.init_hidden(eff_batch, device, dtype=amp_dtype)

            finished = np.zeros(eff_batch, dtype=bool)
            if take < eff_batch:
                finished[take:] = True

            counters = {k: np.zeros(eff_batch, dtype=np.int32) for k in stat_keys}
            prev_is_farm = np.zeros((eff_batch, NUM_TOWER_SLOTS), dtype=bool)
            prev_p1 = np.zeros((eff_batch, NUM_TOWER_SLOTS), dtype=np.int32)
            has_prev_step = np.zeros(eff_batch, dtype=bool)

            for step_i in range(max_steps):
                obs_use = obs0 if v5_seat == 0 else obs1
                tm_use = tm0 if v5_seat == 0 else tm1
                pm_use = pm0 if v5_seat == 0 else pm1
                pb_use = (cand0 if place_mode == "oracle_ptr" else cb0) if v5_seat == 0 else (cand1 if place_mode == "oracle_ptr" else cb1)
                aw_use = (aw0 > 0) if v5_seat == 0 else (aw1 > 0)

                obs_priv_g = torch.from_numpy(obs_use).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
                obs_act_g = apply_sim2real_obs_mask(obs_priv_g, s2r_mask)
                if has_ep_locked:
                    zeros_lk = torch.zeros((eff_batch, 1), dtype=amp_dtype, device=device)
                    obs_act_g = torch.cat((obs_act_g, zeros_lk), dim=-1)
                tm_g = torch.from_numpy(tm_use).to(device, non_blocking=True)
                if forbid_farm:
                    tm_g[:, 4] = False
                    tm_g[:, 21] = False
                pm_g = torch.from_numpy(pm_use.view(np.int32)).to(device, non_blocking=True)
                pb_g = torch.from_numpy(pb_use.view(np.int64)).to(device, non_blocking=True)
                mi_g = torch.from_numpy(mids).to(device, non_blocking=True)
                aw_g = torch.from_numpy(aw_use).to(device, non_blocking=True)

                # Track farm telemetry from V5's own tower slice
                tw = obs_priv_g[:, OWN_TOWERS_START:OWN_TOWERS_END].view(eff_batch, NUM_TOWER_SLOTS, TOWER_FEAT_DIM).float()
                cur_is_farm = ((tw[..., 0] > 0.5) & (tw[..., 2] > 0.5)).cpu().numpy()
                cur_p1 = torch.round(tw[..., 6] * 4.0).to(torch.int32).cpu().numpy()
                cur_farms_live = cur_is_farm.sum(axis=1).astype(np.int32)
                cur_f20_live = (cur_is_farm & (cur_p1 >= 2)).sum(axis=1).astype(np.int32)
                cur_f30_live = (cur_is_farm & (cur_p1 >= 3)).sum(axis=1).astype(np.int32)
                active_env = ~finished
                np.maximum(counters["max_farms"], cur_farms_live * active_env, out=counters["max_farms"])
                np.maximum(counters["max_20"], cur_f20_live * active_env, out=counters["max_20"])
                np.maximum(counters["max_30"], cur_f30_live * active_env, out=counters["max_30"])
                same_live = active_env & has_prev_step
                if same_live.any():
                    s_idx = np.flatnonzero(same_live)
                    delta_fp1 = np.maximum(0, cur_p1[s_idx] - prev_p1[s_idx]) * (prev_is_farm[s_idx] & cur_is_farm[s_idx])
                    counters["upg_farm_p1"][s_idx] += delta_fp1.sum(axis=1).astype(np.int32)
                prev_is_farm = cur_is_farm
                prev_p1 = cur_p1
                has_prev_step |= active_env

                # Measure P(PlaceFarm | legal, R1-R4) on awake active envs
                r_vec = rnd if step_i > 0 else np.rint(obs_priv_g[:, 0].float().cpu().numpy() * 40.0).astype(np.int32)
                r14_pf_mask = active_env & aw_use & (r_vec >= 1) & (r_vec <= 4) & tm_use[:, 4]
                if r14_pf_mask.any():
                    t_logits_probe, _, _ = model.forward_actor_step(obs_act_g, h, z=None)
                    idx_p = torch.from_numpy(np.flatnonzero(r14_pf_mask)).to(device)
                    tl_sel = t_logits_probe[idx_p].float()
                    tm_sel = tm_g[idx_p]
                    tl_sel = tl_sel.masked_fill(~tm_sel, -1e9)
                    probs_pf = torch.softmax(tl_sel, dim=-1)[:, 4]
                    pf_prob_sum += float(probs_pf.sum().item())
                    pf_legal_cnt += int(idx_p.numel())

                out = act_v5_batch(
                    model=model,
                    env=env,
                    player_idx=v5_seat,
                    env_indices_np=None,
                    obs_actor_gpu=obs_act_g,
                    obs_priv_gpu=None,
                    tmask_gpu=tm_g,
                    pmask_gpu=pm_g,
                    place_bits_gpu=pb_g,
                    map_ids_gpu=mi_g,
                    awake_mask_gpu=aw_g,
                    h=h,
                    hc=None,
                    bit_masks_64=bit_masks_64,
                    bit_masks_24=bit_masks_24,
                    bit_masks_16=bit_masks_16,
                    oracle_static_keys=oracle_keys,
                    oracle_cand_xy=cand_xy_g,
                    static_map_grid=static_grid,
                    z_gpu=None,
                    greedy=False,
                    compute_logp=False,
                    amp_dtype=amp_dtype,
                )
                h = out["h"]
                at_np = out["at_np"]
                arg1_np = out["arg1_np"]

                active_aw = active_env & aw_use
                direct_ufp1_step = np.zeros(eff_batch, dtype=np.int32)
                if active_aw.any():
                    counters["farm_places"] += (active_aw & (at_np == 4))
                    if r14_pf_mask.any():
                        pf_chosen_cnt += int(np.sum(r14_pf_mask & (at_np == 4)))
                    u1_idx = np.flatnonzero(active_aw & (at_np == 6))
                    if u1_idx.size > 0:
                        sl_u1 = np.clip(arg1_np[u1_idx], 0, NUM_TOWER_SLOTS - 1)
                        direct_ufp1_step[u1_idx[cur_is_farm[u1_idx, sl_u1]]] = 1

                if v5_seat == 0:
                    env.step_v5_into_bf16(
                        at_np, out["arg1_np"], out["arg2_np"],
                        None, None, None,
                        obs0, tm0, pm0,
                        rew, done, rnd, win, aw0, dt_np,
                        place_mode=place_mode,
                        cand_bits_p0=cand0, coarse_bits_p0=cb0,
                        map_ids=mids,
                    )
                else:
                    at_bot, ac_bot, af_bot, _ = env.expert_greedy_spatial_actions(use_dfa_ref=True)
                    env.step_mixed_v4_v5_into_bf16(
                        False, True,
                        at_bot, ac_bot, af_bot,
                        at_np, out["arg1_np"], out["arg2_np"],
                        obs0, tm0, pm0,
                        obs1, tm1, pm1,
                        rew, done, rnd, win,
                        aw0, aw1,
                        place_mode=place_mode,
                        cand_bits_p0=cand0, cand_bits_p1=cand1,
                        coarse_bits_p0=cb0, coarse_bits_p1=cb1,
                        map_ids=mids,
                    )

                done_mask = done > 0.5
                if done_mask.any():
                    just_done = done_mask & (~finished)
                    if just_done.any():
                        for i in np.flatnonzero(just_done):
                            if direct_ufp1_step[i] > 0:
                                counters["upg_farm_p1"][i] += direct_ufp1_step[i]
                            finished[i] = True
                            has_prev_step[i] = False
                            rounds_list.append(int(rnd[i]))
                            wc = int(win[i])
                            # win > 0 means P0 won, win < 0 means P1 won
                            v5_won = (wc > 0) if v5_seat == 0 else (wc < 0)
                            v5_lost = (wc < 0) if v5_seat == 0 else (wc > 0)
                            if v5_won:
                                wins += 1
                                game_scores.append(1.0)
                            elif v5_lost:
                                losses += 1
                                game_scores.append(0.0)
                            else:
                                draws += 1
                                game_scores.append(0.5)
                            for k in stat_keys:
                                game_stats[k].append(float(counters[k][i]))
                    h[:, torch.from_numpy(done_mask).to(device), :] = 0.0

                if finished.all():
                    break

            remaining -= take

    return {
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "game_scores": game_scores,
        "rounds": rounds_list,
        "game_stats": game_stats,
        "pf_prob_sum": pf_prob_sum,
        "pf_legal_cnt": pf_legal_cnt,
        "pf_chosen_cnt": pf_chosen_cnt,
    }


def eval_vs_dfa_ref(
    *,
    model: Any,
    meta: Dict[str, Any],
    map_path: str,
    n_games: int,
    batch_size: int,
    data_dir: str,
    frame_skip: int,
    max_ticks: int,
    seed: int,
    sim2real: bool,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> Dict[str, Any]:
    h0 = _run_half_vs_dfa_ref(
        model=model, meta=meta, v5_seat=0, map_path=map_path, n_games=int(n_games),
        batch_size=batch_size, data_dir=data_dir, frame_skip=frame_skip,
        max_ticks=max_ticks, seed=seed, sim2real=sim2real, device=device, amp_dtype=amp_dtype,
    )

    wins = h0["wins"]
    draws = h0["draws"]
    losses = h0["losses"]
    total = wins + draws + losses
    score = (wins + 0.5 * draws) / max(total, 1)
    scores_arr = np.asarray(h0["game_scores"], dtype=np.float64)
    rng = np.random.default_rng(int(seed) + 77)
    if scores_arr.size > 0:
        idx = rng.integers(0, scores_arr.size, size=(5000, scores_arr.size))
        ci_lo, ci_hi = np.percentile(scores_arr[idx].mean(axis=1), [2.5, 97.5])
        ci_lo, ci_hi = float(ci_lo), float(ci_hi)
    else:
        ci_lo, ci_hi = 0.0, 1.0

    rounds = h0["rounds"]
    avg_r = float(np.mean(rounds)) if rounds else 0.0
    r18_pct = 100.0 * float(np.mean([r >= 18 for r in rounds])) if rounds else 0.0
    r20_pct = 100.0 * float(np.mean([r >= 20 for r in rounds])) if rounds else 0.0

    mf = list(h0["game_stats"]["max_farms"])
    ufp1 = list(h0["game_stats"]["upg_farm_p1"])
    m20 = list(h0["game_stats"]["max_20"])
    m30 = list(h0["game_stats"]["max_30"])
    farm_pct = 100.0 * float(np.mean([x >= 1.0 for x in mf])) if mf else 0.0

    pf_legal = h0["pf_legal_cnt"]
    pf_prob_sum = h0["pf_prob_sum"]
    pf_chosen = h0["pf_chosen_cnt"]
    p_pf_r14 = (pf_prob_sum / pf_legal) if pf_legal > 0 else 0.0
    emp_pf_r14 = (pf_chosen / pf_legal) if pf_legal > 0 else 0.0

    return {
        "map": Path(map_path).stem,
        "seat": "P0",
        "games": total,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "score": round(score, 4),
        "ci95_lo": round(ci_lo, 4),
        "ci95_hi": round(ci_hi, 4),
        "avg_round": round(avg_r, 2),
        "r18_pct": round(r18_pct, 1),
        "r20_pct": round(r20_pct, 1),
        "farm_pct": round(farm_pct, 1),
        "max_farms": round(float(np.mean(mf)), 3),
        "upg_farm_p1": round(float(np.mean(ufp1)), 3),
        "max_20_plus": round(float(np.mean(m20)), 3),
        "max_30_plus": round(float(np.mean(m30)), 3),
        "p_place_farm_r1_4": round(p_pf_r14, 5),
        "emp_place_farm_r1_4": round(emp_pf_r14, 5),
        "pf_legal_steps_r1_4": pf_legal,
    }


def main() -> int:
    p = argparse.ArgumentParser(description="R11 Farm Ladder Gate & Mirrored Native DfaReferenceBot Eval")
    p.add_argument("--ckpts", nargs="+", required=True)
    p.add_argument("--maps", nargs="+", default=["data/maps/offside.toml", "data/maps/concrete_alley.toml"])
    p.add_argument("--games-per-map", nargs="+", type=int, default=[200, 100])
    p.add_argument("--batch-size", type=int, default=100)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--frame-skip", type=int, default=6)
    p.add_argument("--max-ticks", type=int, default=20000)
    p.add_argument("--seed", type=int, default=202611)
    p.add_argument("--sim2real", action="store_true", default=True)
    p.add_argument("--out-json", default="")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    games_list = list(args.games_per_map)
    if len(games_list) == 1 and len(args.maps) > 1:
        games_list = games_list * len(args.maps)
    assert len(games_list) == len(args.maps), "--games-per-map must have 1 entry or match len(--maps)"

    t0 = time.perf_counter()
    results: Dict[str, Any] = {"checkpoints": {}}

    for ck_str in args.ckpts:
        ck_p = Path(ck_str)
        label = f"{ck_p.parent.name}/{ck_p.stem}"
        model, meta = _load_v5_for_eval(
            ck_p, device=device, amp_dtype=amp_dtype, allow_hash_mismatch=True
        )
        bias_info = inspect_place_farm_bias(model)
        ck_res: Dict[str, Any] = {
            "path": str(ck_p),
            "update": meta.get("update", 0),
            "bias": bias_info,
            "maps": {},
        }
        print(
            f"\n[{label}] upd={meta.get('update', 0)} | "
            f"actor_type.bias[4]={bias_info['bias_place_farm']:+.4f} "
            f"(rank {bias_info['rank_place_farm']}/{bias_info['num_types']})",
            flush=True,
        )
        for m_idx, (mp, ng) in enumerate(zip(args.maps, games_list)):
            r = eval_vs_dfa_ref(
                model=model, meta=meta, map_path=mp, n_games=ng,
                batch_size=args.batch_size, data_dir=args.data_dir,
                frame_skip=args.frame_skip, max_ticks=args.max_ticks,
                seed=args.seed + m_idx * 997, sim2real=args.sim2real,
                device=device, amp_dtype=amp_dtype,
            )
            ck_res["maps"][r["map"]] = r
            print(
                f"  {r['map']:15s} ({r['games']:3d}g, seat=P0): W-D-L={r['wins']}-{r['draws']}-{r['losses']} "
                f"Score={100*r['score']:5.1f}% [{100*r['ci95_lo']:4.1f},{100*r['ci95_hi']:4.1f}] | "
                f"AvgR={r['avg_round']:4.1f} R18+={r['r18_pct']:4.1f}% R20+={r['r20_pct']:4.1f}% | "
                f"Farm%={r['farm_pct']:5.1f}% MaxF={r['max_farms']:.2f} UpgFP1={r['upg_farm_p1']:.2f} "
                f"Max20+={r['max_20_plus']:.2f} Max30+={r['max_30_plus']:.2f} | "
                f"P(PF|R1-4)={100*r['p_place_farm_r1_4']:5.2f}% (n={r['pf_legal_steps_r1_4']})",
                flush=True,
            )
        results["checkpoints"][label] = ck_res

    results["elapsed_s"] = round(time.perf_counter() - t0, 2)
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nSaved -> {out_p} ({results['elapsed_s']:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
