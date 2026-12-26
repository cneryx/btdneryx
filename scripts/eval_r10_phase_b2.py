"""
Phase B2 Evaluator — 300-Update 100%-Locked Farming Discovery Gate (`scripts/eval_r10_phase_b2.py`).

Evaluates Phase B2 arms (`b2_warm_eps003`, `b2_fresh_eps002`) under 100%-locked
`RandLock U[14..26]` (`ep_locked=1.0`, `T=1.0`, `sim2real=True`) on Offside (`200` games each)
against:
  1. `Grandmaster` (built-in scripted bot, mode 21)
  2. `v4_macro_v1` (mirror-balanced 100 seeds x 2 seats = 200 games, native V4 spatial)

Measures:
  - W-D-L, (W+0.5D)/N with exact 95% CI (bootstrap + Wilson; paired-by-seed bootstrap vs v4_macro_v1)
  - AvgR, R20+%, Farm%, MaxFarms, UpgFarmP1, Max 2-0+ Farms/g (plus 3-0+ and 4-0+)
  - Exact P(PlaceFarm | legal) in R1-R8 from live policy softmax probabilities
  - actor_type.bias[4] (and rank among 52 action types) vs v5_psro_g2_s1 baseline
  - PlaceFarm training count progression U10 -> U300 & RLockP=1.00 verification from logs

Saves raw JSON to `logs/r10_probes/phase_b2_farming_discovery.json`.
"""

from __future__ import annotations

import argparse
import collections
import datetime as _dt
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("RAYON_NUM_THREADS", str(max(1, (os.cpu_count() or 12) - 1)))

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import btdb_env
from rl.rand_lock import RandLockController, resolve_rand_lock_action_indices
from rl.train_spatial import (
    SPATIAL_NUM_TYPES,
    V4_OBS_DIM,
    act_spatial_batch,
    apply_sim2real_obs_mask as apply_v4_sim2real,
    build_sim2real_obs_mask as build_v4_sim2real_mask,
    load_spatial_model,
)
import rl.train_v5 as tv5
from scripts.eval_v5_scoreboard import wilson_ci


DATA_DIR = "data"
OFFSIDE_MAP = "data/maps/offside.toml"
FRAME_SKIP = 6
MAX_TICKS = 20000
BOOT_RESAMPLES = 5000
ACT_PLACE_FARM = 4
ACT_UPGRADE_P1 = 6


def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def _decode_v5_bf16_round(obs_u16: np.ndarray) -> np.ndarray:
    r_f32 = (obs_u16[:, 0].astype(np.uint32) << 16).view(np.float32)
    return np.rint(r_f32 * 40.0).astype(np.int32)


def _count_own_farms_and_tiers(obs_f32: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    tw = obs_f32[:, tv5.OWN_TOWERS_START : tv5.OWN_TOWERS_END].reshape(-1, tv5.NUM_TOWER_SLOTS, tv5.TOWER_FEAT_DIM)
    is_farm = (tw[:, :, 0] > 0.5) & (tw[:, :, 2] > 0.5)
    p1 = np.rint(tw[:, :, 6] * 4.0).astype(np.int32)
    n_farm = is_farm.sum(axis=1).astype(np.int32)
    n_plant = (is_farm & (p1 >= 2)).sum(axis=1).astype(np.int32)
    n_repub = (is_farm & (p1 >= 3)).sum(axis=1).astype(np.int32)
    n_brf = (is_farm & (p1 >= 4)).sum(axis=1).astype(np.int32)
    return n_farm, n_plant, n_repub, n_brf


def _slot_is_farm(obs_f32_row: np.ndarray, slot: int) -> bool:
    if slot < 0 or slot >= tv5.NUM_TOWER_SLOTS:
        return False
    b = tv5.OWN_TOWERS_START + slot * tv5.TOWER_FEAT_DIM
    return bool(obs_f32_row[b] > 0.5 and obs_f32_row[b + 2] > 0.5)


def _bootstrap_ci_1d(vals: np.ndarray, n_boot: int = BOOT_RESAMPLES, seed: int = 20261002) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    n = arr.size
    if n == 0:
        return {"mean_pct": 0.0, "ci95_lo_pct": 0.0, "ci95_hi_pct": 100.0, "n": 0}
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_boot), n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "mean_pct": round(100.0 * float(arr.mean()), 2),
        "ci95_lo_pct": round(100.0 * float(lo), 2),
        "ci95_hi_pct": round(100.0 * float(hi), 2),
        "n": int(n),
    }


def _paired_bootstrap_ci(
    records: List[Dict[str, Any]],
    pair_key: str = "seed",
    score_key: str = "score",
    n_boot: int = BOOT_RESAMPLES,
    seed: int = 20261003,
) -> Dict[str, float]:
    by_pair: Dict[Any, List[float]] = collections.defaultdict(list)
    for r in records:
        by_pair[r[pair_key]].append(float(r[score_key]))
    pair_means = np.asarray([float(np.mean(v)) for v in by_pair.values()], dtype=np.float64)
    n_pairs = pair_means.size
    if n_pairs == 0:
        return {"mean_pct": 0.0, "ci95_lo_pct": 0.0, "ci95_hi_pct": 100.0, "n_pairs": 0}
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n_pairs, size=(int(n_boot), n_pairs))
    means = pair_means[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "mean_pct": round(100.0 * float(pair_means.mean()), 2),
        "ci95_lo_pct": round(100.0 * float(lo), 2),
        "ci95_hi_pct": round(100.0 * float(hi), 2),
        "n_pairs": int(n_pairs),
    }


def _inspect_bias4(ckpt_path: Path) -> Dict[str, Any]:
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sd = ck.get("model", ck)
    bias = sd["actor_type.bias"].detach().float().cpu().numpy()
    b4 = float(bias[ACT_PLACE_FARM])
    rank_desc = int(np.sum(bias > b4)) + 1  # 1 = highest, 52 = lowest
    return {
        "path": str(ckpt_path),
        "update": int(ck.get("update", -1)),
        "obs_dim": int(ck.get("obs_dim", -1)),
        "has_ep_locked_feature": bool(ck.get("has_ep_locked_feature", False)),
        "actor_type_bias_4": round(b4, 6),
        "bias_4_rank_of_52": rank_desc,
        "bias_min": round(float(bias.min()), 6),
        "bias_max": round(float(bias.max()), 6),
        "bias_mean": round(float(bias.mean()), 6),
    }


def _parse_training_progression(jsonl_path: Path, log_path: Path) -> Dict[str, Any]:
    progression: List[Dict[str, Any]] = []
    if log_path.exists():
        pat = re.compile(
            r"\[U\s*(\d+)\s*/\s*\d+\]\s+WR=\s*([0-9.]+)%\s*\(n=\s*(\d+)\)\s+R=\s*([0-9.]+)"
            r".*?RLockP=([0-9.]+)\((\d+)%\).*?F=(\d+)"
        )
        pat_no_rl = re.compile(
            r"\[U\s*(\d+)\s*/\s*\d+\]\s+WR=\s*([0-9.]+)%\s*\(n=\s*(\d+)\)\s+R=\s*([0-9.]+)"
            r".*?F=(\d+)"
        )
        for ln in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
            m = pat.search(ln)
            if m:
                progression.append(
                    {
                        "upd": int(m.group(1)),
                        "wr_pct": float(m.group(2)),
                        "n_ep": int(m.group(3)),
                        "avg_r": float(m.group(4)),
                        "rlock_p": float(m.group(5)),
                        "rlock_active_pct": int(m.group(6)),
                        "place_farm_count": int(m.group(7)),
                    }
                )
            else:
                m2 = pat_no_rl.search(ln)
                if m2:
                    progression.append(
                        {
                            "upd": int(m2.group(1)),
                            "wr_pct": float(m2.group(2)),
                            "n_ep": int(m2.group(3)),
                            "avg_r": float(m2.group(4)),
                            "rlock_p": None,
                            "rlock_active_pct": None,
                            "place_farm_count": int(m2.group(5)),
                        }
                    )

    jsonl_rows: List[Dict[str, Any]] = []
    if jsonl_path.exists():
        for ln in jsonl_path.read_text(encoding="utf-8", errors="replace").splitlines():
            ln = ln.strip()
            if ln:
                jsonl_rows.append(json.loads(ln))

    all_rlock_p = [r["rlock_p"] for r in progression if r.get("rlock_p") is not None]
    rlock_verified_100 = bool(all_rlock_p) and all(abs(p - 1.0) < 1e-6 for p in all_rlock_p)
    milestones = {}
    for target_u in (10, 50, 100, 150, 200, 250, 300):
        cand = [r for r in progression if r["upd"] == target_u]
        if cand:
            milestones[f"U{target_u}"] = cand[-1]
    return {
        "num_log_points": len(progression),
        "num_jsonl_points": len(jsonl_rows),
        "rlock_p_all_1_00": rlock_verified_100,
        "milestones": milestones,
        "full_progression": progression,
    }


@torch.no_grad()
def _compute_p_place_farm_r1_8(
    model: Any,
    obs_actor_gpu: torch.Tensor,
    h_pre: torch.Tensor,
    tm_gpu: torch.Tensor,
    z_gpu: Optional[torch.Tensor],
    active_awake_r1_8_np: np.ndarray,
    amp_dtype: torch.dtype,
) -> np.ndarray:
    """Computes exact P(PlaceFarm | legal) for active awake envs in R1..8 where PlaceFarm is legal."""
    legal_mask = active_awake_r1_8_np & tm_gpu[:, ACT_PLACE_FARM].detach().cpu().numpy()
    idxs = np.flatnonzero(legal_mask)
    if idxs.size == 0:
        return np.empty((0,), dtype=np.float64)
    idx_t = torch.from_numpy(idxs).to(obs_actor_gpu.device)
    obs_sub = obs_actor_gpu.index_select(0, idx_t)
    h_sub = h_pre.index_select(1, idx_t)
    z_sub = z_gpu.index_select(0, idx_t) if z_gpu is not None else None
    tm_sub = tm_gpu.index_select(0, idx_t)
    with torch.amp.autocast(device_type=obs_actor_gpu.device.type, dtype=amp_dtype, enabled=(obs_actor_gpu.device.type == "cuda")):
        type_logits, _, _ = model.forward_actor_step(obs_sub, h_sub, z=z_sub)
    logits_f = type_logits.float().masked_fill(~tm_sub, -1e9)
    probs = torch.softmax(logits_f, dim=-1)
    return probs[:, ACT_PLACE_FARM].detach().cpu().numpy().astype(np.float64)


@torch.no_grad()
def eval_locked_vs_grandmaster(
    model: Any,
    meta: Dict[str, Any],
    device: torch.device,
    amp_dtype: torch.dtype,
    n_games: int = 200,
    batch_size: int = 100,
    seed_base: int = 220001,
) -> Dict[str, Any]:
    bit_masks_64 = tv5._make_bit_masks_64(device)
    bit_masks_24 = tv5._make_bit_masks_24(device)
    bit_masks_16 = tv5._make_bit_masks_16(device)

    model_obs_dim = int(model.obs_dim)
    has_ep_locked = bool(getattr(model, "has_ep_locked_feature", False))
    s2r_mask = tv5.build_sim2real_obs_mask(model_obs_dim, device, amp_dtype)
    disable_reserve = bool(meta.get("disable_reserve", True))
    wait1_only = bool(meta.get("wait1_only", False))
    strat_z = str(meta.get("strategy_z", ""))

    probe_env = btdb_env.VecOffsideEnv(DATA_DIR, 1, FRAME_SKIP, MAX_TICKS, 21, 0.0, False, [OFFSIDE_MAP], 0, True, False, 1)
    cf_probe, cxy_probe = probe_env.v5_oracle_table(tv5.V5_ORACLE_K_DEFAULT)
    cand_feats_g = torch.from_numpy(cf_probe).to(device, dtype=amp_dtype)
    cand_xy_g = torch.from_numpy(cxy_probe).to(device, dtype=torch.float32)
    oracle_keys = model.encode_oracle_static_keys(cand_feats_g)
    del probe_env

    scores: List[float] = []
    rounds: List[int] = []
    wins = draws = losses = 0
    farm_games = 0
    max_farms_list: List[int] = []
    max_20_list: List[int] = []
    max_30_list: List[int] = []
    max_40_list: List[int] = []
    upg_farm_p1_list: List[int] = []
    place_farm_list: List[int] = []
    p_farm_r1_8_samples: List[np.ndarray] = []

    for ch_start in range(0, n_games, batch_size):
        B = min(batch_size, n_games - ch_start)
        cur_seed = seed_base + ch_start
        env = btdb_env.VecOffsideEnv(
            DATA_DIR, B, FRAME_SKIP, MAX_TICKS, 21, 0.0, False, [OFFSIDE_MAP], 0, True, False, cur_seed
        )
        if disable_reserve:
            env.set_disable_reserve(True)
        if wait1_only:
            env.set_wait1_only(True)

        rlock = RandLockController(
            num_envs=B,
            arch="v5",
            total_updates=1000,
            anneal_start=300,
            anneal_end=600,
            min_round=14,
            max_round=26,
            schedule="cosine",
            data_dir=DATA_DIR,
            seed=cur_seed + 777,
        )
        rlock.reset_episodes(env_indices=None, upd=0)
        assert bool(rlock.ep_locked.all()), "Expected 100% ep_locked=True"
        if hasattr(env, "set_rush_lock_per_env"):
            env.set_rush_lock_filter(
                26,
                locked_send_indices=list(rlock.send_indices),
                ep_locked=rlock.ep_locked,
                unlock_rounds=rlock.unlock_round.astype(np.uint32),
            )
        else:
            env.set_rush_lock_filter(
                26,
                locked_send_indices=list(rlock.send_indices),
                ep_locked=rlock.ep_locked,
            )

        z_gpu = (
            tv5.make_strategy_z_tensor(strat_z, B, int(getattr(model, "z_dim", 0)), device, amp_dtype)
            if strat_z
            else None
        )

        obs0_np = np.empty((B, tv5.V5_OBS_DIM), dtype=np.uint16)
        tm0_np = np.empty((B, tv5.V5_NUM_TYPES), dtype=np.bool_)
        pm0_np = np.empty((B, tv5.V5_NUM_PTR_TYPES), dtype=np.uint32)
        cand0_np = np.empty((B, 3, 2), dtype=np.uint64)
        rew_np = np.empty((B,), dtype=np.float32)
        done_np = np.empty((B,), dtype=np.float32)
        rnd_np = np.empty((B,), dtype=np.int32)
        win_np = np.empty((B,), dtype=np.int32)
        aw0_np = np.ones((B,), dtype=np.uint8)
        dt0_np = np.ones((B,), dtype=np.uint8)
        mids_np = np.empty((B,), dtype=np.int64)
        dummy_at = np.zeros((B,), dtype=np.int64)

        env.reset_v5_into_bf16(
            obs0_np, tm0_np, pm0_np,
            place_mode="oracle_ptr",
            cand_bits_p0=cand0_np,
            map_ids=mids_np,
        )
        aw0_np.fill(1)
        h = model.init_hidden(B, device, dtype=amp_dtype)
        finished = np.zeros(B, dtype=bool)

        cur_max_f = np.zeros(B, dtype=np.int32)
        cur_max_20 = np.zeros(B, dtype=np.int32)
        cur_max_30 = np.zeros(B, dtype=np.int32)
        cur_max_40 = np.zeros(B, dtype=np.int32)
        cur_upg_fp1 = np.zeros(B, dtype=np.int32)
        cur_place_f = np.zeros(B, dtype=np.int32)

        max_steps = (MAX_TICKS // FRAME_SKIP) + 16
        for _ in range(max_steps):
            active = ~finished
            if not active.any():
                break

            o_f32 = _bf16_u16_to_f32(obs0_np)
            nf, n20, n30, n40 = _count_own_farms_and_tiers(o_f32)
            cur_max_f = np.where(active, np.maximum(cur_max_f, nf), cur_max_f)
            cur_max_20 = np.where(active, np.maximum(cur_max_20, n20), cur_max_20)
            cur_max_30 = np.where(active, np.maximum(cur_max_30, n30), cur_max_30)
            cur_max_40 = np.where(active, np.maximum(cur_max_40, n40), cur_max_40)

            cur_r = _decode_v5_bf16_round(obs0_np)
            rlock.apply_mask_inplace(tm0_np, cur_r)
            ep_lk_np = rlock.ep_locked_feature(cur_r)

            o_priv_raw = torch.from_numpy(obs0_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
            if has_ep_locked:
                ep_lk_g = torch.from_numpy(ep_lk_np).to(device=device, dtype=amp_dtype, non_blocking=True).unsqueeze(1)
                o_priv = torch.cat((o_priv_raw, ep_lk_g), dim=1)
            else:
                o_priv = o_priv_raw
            o_act = tv5.apply_sim2real_obs_mask(o_priv, s2r_mask)

            tm_g = torch.from_numpy(tm0_np).to(device, non_blocking=True)
            if disable_reserve:
                tm_g[:, 18:24] = False
            if wait1_only:
                tm_g[:, 1:3] = False
            pm_g = torch.from_numpy(pm0_np.view(np.int32)).to(device, non_blocking=True)
            cb_g = torch.from_numpy(cand0_np.view(np.int64)).to(device, non_blocking=True)
            mi_g = torch.from_numpy(mids_np).to(device, non_blocking=True)
            aw_bool = aw0_np > 0
            aw_g = torch.from_numpy(aw_bool).to(device, non_blocking=True)

            # Record P(PlaceFarm | legal) in R1..8
            r1_8_mask = active & aw_bool & (cur_r >= 1) & (cur_r <= 8)
            if r1_8_mask.any():
                p_vals = _compute_p_place_farm_r1_8(model, o_act, h, tm_g, z_gpu, r1_8_mask, amp_dtype)
                if p_vals.size > 0:
                    p_farm_r1_8_samples.append(p_vals)

            out = tv5.act_v5_batch(
                model=model,
                env=env,
                player_idx=0,
                env_indices_np=None,
                obs_actor_gpu=o_act,
                obs_priv_gpu=None,
                tmask_gpu=tm_g,
                pmask_gpu=pm_g,
                place_bits_gpu=cb_g,
                map_ids_gpu=mi_g,
                awake_mask_gpu=aw_g,
                h=h,
                hc=None,
                bit_masks_64=bit_masks_64,
                bit_masks_24=bit_masks_24,
                bit_masks_16=bit_masks_16,
                oracle_static_keys=oracle_keys,
                oracle_cand_xy=cand_xy_g,
                static_map_grid=None,
                z_gpu=z_gpu,
                greedy=False,
                compute_logp=False,
                amp_dtype=amp_dtype,
            )
            h = out["h"]
            at = out["at_np"]
            a1 = out["arg1_np"]
            a2 = out["arg2_np"]

            act_aw = active & aw_bool
            for i in np.flatnonzero(act_aw):
                ai = int(at[i])
                if ai == ACT_PLACE_FARM:
                    cur_place_f[i] += 1
                elif ai == ACT_UPGRADE_P1 and _slot_is_farm(o_f32[i], int(a1[i])):
                    cur_upg_fp1[i] += 1

            env.step_v5_into_bf16(
                at, a1, a2,
                dummy_at, dummy_at, dummy_at,
                obs0_np, tm0_np, pm0_np,
                rew_np, done_np, rnd_np, win_np, aw0_np, dt0_np,
                place_mode="oracle_ptr",
                cand_bits_p0=cand0_np,
                map_ids=mids_np,
            )

            done_mask = done_np > 0.5
            if done_mask.any():
                just_done = done_mask & (~finished)
                for i in np.flatnonzero(just_done):
                    finished[i] = True
                    rounds.append(int(rnd_np[i]))
                    wc = int(win_np[i])
                    if wc > 0:
                        wins += 1
                        scores.append(1.0)
                    elif wc < 0:
                        losses += 1
                        scores.append(0.0)
                    else:
                        draws += 1
                        scores.append(0.5)
                    if cur_max_f[i] > 0 or cur_place_f[i] > 0:
                        farm_games += 1
                    max_farms_list.append(int(cur_max_f[i]))
                    max_20_list.append(int(cur_max_20[i]))
                    max_30_list.append(int(cur_max_30[i]))
                    max_40_list.append(int(cur_max_40[i]))
                    upg_farm_p1_list.append(int(cur_upg_fp1[i]))
                    place_farm_list.append(int(cur_place_f[i]))
                d_gpu = torch.from_numpy(done_mask).to(device)
                h[:, d_gpu, :] = 0.0

        del env

    comp = wins + draws + losses
    wr, w_lo, w_hi = wilson_ci(wins + 0.5 * draws, comp)
    boot = _bootstrap_ci_1d(np.asarray(scores, dtype=np.float64), seed=seed_base + 99)
    r_arr = np.asarray(rounds, dtype=np.float64)
    p_all = np.concatenate(p_farm_r1_8_samples) if p_farm_r1_8_samples else np.empty((0,), dtype=np.float64)
    return {
        "opponent": "Grandmaster",
        "protocol": "locked_randlock_U14_26_ep_locked_1.0",
        "games": int(comp),
        "wins": int(wins),
        "draws": int(draws),
        "losses": int(losses),
        "wdl": f"{wins}-{draws}-{losses}",
        "score_pct": round(100.0 * wr, 2),
        "wilson_ci95_pct": [round(100.0 * w_lo, 2), round(100.0 * w_hi, 2)],
        "boot_ci95_pct": [boot["ci95_lo_pct"], boot["ci95_hi_pct"]],
        "avg_round": round(float(r_arr.mean()), 2) if comp > 0 else 0.0,
        "r20_pct": round(100.0 * float(np.mean(r_arr >= 20.0)), 2) if comp > 0 else 0.0,
        "farm_pct": round(100.0 * farm_games / max(comp, 1), 2),
        "max_farms": round(float(np.mean(max_farms_list)), 3) if comp > 0 else 0.0,
        "upg_farm_p1": round(float(np.mean(upg_farm_p1_list)), 3) if comp > 0 else 0.0,
        "max_20_farms": round(float(np.mean(max_20_list)), 3) if comp > 0 else 0.0,
        "max_30_farms": round(float(np.mean(max_30_list)), 3) if comp > 0 else 0.0,
        "max_40_farms": round(float(np.mean(max_40_list)), 3) if comp > 0 else 0.0,
        "place_farm_per_game": round(float(np.mean(place_farm_list)), 3) if comp > 0 else 0.0,
        "p_place_farm_legal_r1_8": {
            "mean": round(float(p_all.mean()), 6) if p_all.size > 0 else 0.0,
            "median": round(float(np.median(p_all)), 6) if p_all.size > 0 else 0.0,
            "p90": round(float(np.percentile(p_all, 90)), 6) if p_all.size > 0 else 0.0,
            "n_steps": int(p_all.size),
        },
        "_p_samples": p_all,
    }


@torch.no_grad()
def eval_locked_vs_v4_macro(
    v5_model: Any,
    v5_meta: Dict[str, Any],
    v4_model: Any,
    device: torch.device,
    amp_dtype: torch.dtype,
    n_seeds: int = 100,
    batch_size: int = 100,
    seed_base: int = 230001,
) -> Dict[str, Any]:
    bit_masks_64 = tv5._make_bit_masks_64(device)
    bit_masks_24 = tv5._make_bit_masks_24(device)
    bit_masks_16 = tv5._make_bit_masks_16(device)

    model_obs_dim = int(v5_model.obs_dim)
    has_ep_locked = bool(getattr(v5_model, "has_ep_locked_feature", False))
    v5_s2r = tv5.build_sim2real_obs_mask(model_obs_dim, device, amp_dtype)
    v4_s2r = build_v4_sim2real_mask(V4_OBS_DIM, device, amp_dtype)
    v4_rlock_act_idx, _, _ = resolve_rand_lock_action_indices("v4", data_dir=DATA_DIR)

    disable_reserve = bool(v5_meta.get("disable_reserve", True))
    wait1_only = bool(v5_meta.get("wait1_only", False))
    strat_z = str(v5_meta.get("strategy_z", ""))

    probe_env = btdb_env.VecOffsideEnv(DATA_DIR, 1, FRAME_SKIP, MAX_TICKS, 0, 0.0, False, [OFFSIDE_MAP], 0, True, False, 1)
    sp_tab = torch.from_numpy(probe_env.map_spatial_table()).to(device, dtype=amp_dtype)
    v4_k_table = v4_model.encode_coarse_table(sp_tab)
    cf_probe, cxy_probe = probe_env.v5_oracle_table(tv5.V5_ORACLE_K_DEFAULT)
    cand_feats_g = torch.from_numpy(cf_probe).to(device, dtype=amp_dtype)
    cand_xy_g = torch.from_numpy(cxy_probe).to(device, dtype=torch.float32)
    oracle_keys = v5_model.encode_oracle_static_keys(cand_feats_g)
    del probe_env

    records: List[Dict[str, Any]] = []
    p_farm_r1_8_samples: List[np.ndarray] = []

    for v5_is_p0 in (True, False):
        v5_pi = 0 if v5_is_p0 else 1
        v4_pi = 1 if v5_is_p0 else 0
        for ch_start in range(0, n_seeds, batch_size):
            B = min(batch_size, n_seeds - ch_start)
            cur_seed = seed_base + ch_start
            env = btdb_env.VecOffsideEnv(
                DATA_DIR, B, FRAME_SKIP, MAX_TICKS, 0, 0.0, False, [OFFSIDE_MAP], 0, True, False, cur_seed
            )
            if disable_reserve:
                env.set_disable_reserve(True)
            if wait1_only:
                env.set_wait1_only(True)

            # Identical unlock_round draw per seed across both mirrored seats!
            rlock = RandLockController(
                num_envs=B,
                arch="v5",
                total_updates=1000,
                anneal_start=300,
                anneal_end=600,
                min_round=14,
                max_round=26,
                schedule="cosine",
                data_dir=DATA_DIR,
                seed=cur_seed + 1777,
            )
            rlock.reset_episodes(env_indices=None, upd=0)
            assert bool(rlock.ep_locked.all()), "Expected 100% ep_locked=True"

            z_gpu = (
                tv5.make_strategy_z_tensor(strat_z, B, int(getattr(v5_model, "z_dim", 0)), device, amp_dtype)
                if strat_z
                else None
            )

            obs0_np = np.empty((B, tv5.V5_OBS_DIM), dtype=np.uint16)
            tm0_np = np.empty((B, tv5.V5_NUM_TYPES), dtype=np.bool_)
            pm0_np = np.empty((B, tv5.V5_NUM_PTR_TYPES), dtype=np.uint32)
            cand0_np = np.empty((B, 3, 2), dtype=np.uint64)

            obs1_np = np.empty((B, tv5.V5_OBS_DIM), dtype=np.uint16)
            tm1_np = np.empty((B, tv5.V5_NUM_TYPES), dtype=np.bool_)
            pm1_np = np.empty((B, tv5.V5_NUM_PTR_TYPES), dtype=np.uint32)
            cand1_np = np.empty((B, 3, 2), dtype=np.uint64)

            v4_tm_np = np.empty((B, SPATIAL_NUM_TYPES), dtype=np.bool_)
            rew_np = np.empty((B,), dtype=np.float32)
            done_np = np.empty((B,), dtype=np.float32)
            rnd_np = np.empty((B,), dtype=np.int32)
            win_np = np.empty((B,), dtype=np.int32)
            aw0_np = np.ones((B,), dtype=np.uint8)
            aw1_np = np.ones((B,), dtype=np.uint8)
            mids_np = np.empty((B,), dtype=np.int64)

            env.reset_v5_into_bf16(
                obs0_np, tm0_np, pm0_np,
                place_mode="oracle_ptr",
                cand_bits_p0=cand0_np,
                obs_p1=obs1_np,
                type_mask_p1=tm1_np,
                ptr_mask_p1=pm1_np,
                cand_bits_p1=cand1_np,
                map_ids=mids_np,
            )
            aw0_np.fill(1)
            aw1_np.fill(1)
            h_v5 = v5_model.init_hidden(B, device, dtype=amp_dtype)
            h_v4 = v4_model.init_hidden(B, device, dtype=amp_dtype)
            finished = np.zeros(B, dtype=bool)

            v5_max_f = np.zeros(B, dtype=np.int32)
            v5_max_20 = np.zeros(B, dtype=np.int32)
            v5_max_30 = np.zeros(B, dtype=np.int32)
            v5_max_40 = np.zeros(B, dtype=np.int32)
            v5_upg_fp1 = np.zeros(B, dtype=np.int32)
            v5_place_f = np.zeros(B, dtype=np.int32)

            v4_max_f = np.zeros(B, dtype=np.int32)
            v4_max_20 = np.zeros(B, dtype=np.int32)

            max_steps = (MAX_TICKS // FRAME_SKIP) + 16
            for _ in range(max_steps):
                active = ~finished
                if not active.any():
                    break

                o_v5_u16 = obs0_np if v5_is_p0 else obs1_np
                tm_v5_np = tm0_np if v5_is_p0 else tm1_np
                pm_v5_np = pm0_np if v5_is_p0 else pm1_np
                cb_v5_np = cand0_np if v5_is_p0 else cand1_np
                aw_v5_np = (aw0_np if v5_is_p0 else aw1_np) > 0
                o_v4_u16 = obs1_np if v5_is_p0 else obs0_np

                o_v5_f32 = _bf16_u16_to_f32(o_v5_u16)
                o_v4_f32 = _bf16_u16_to_f32(o_v4_u16)
                nf5, n20_5, n30_5, n40_5 = _count_own_farms_and_tiers(o_v5_f32)
                nf4, n20_4, _, _ = _count_own_farms_and_tiers(o_v4_f32)
                v5_max_f = np.where(active, np.maximum(v5_max_f, nf5), v5_max_f)
                v5_max_20 = np.where(active, np.maximum(v5_max_20, n20_5), v5_max_20)
                v5_max_30 = np.where(active, np.maximum(v5_max_30, n30_5), v5_max_30)
                v5_max_40 = np.where(active, np.maximum(v5_max_40, n40_5), v5_max_40)
                v4_max_f = np.where(active, np.maximum(v4_max_f, nf4), v4_max_f)
                v4_max_20 = np.where(active, np.maximum(v4_max_20, n20_4), v4_max_20)

                cur_r = _decode_v5_bf16_round(o_v5_u16)
                rlock.apply_mask_inplace(tm_v5_np, cur_r)
                ep_lk_np = rlock.ep_locked_feature(cur_r)

                o_v5_priv_raw = torch.from_numpy(o_v5_u16).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
                if has_ep_locked:
                    ep_lk_g = torch.from_numpy(ep_lk_np).to(device=device, dtype=amp_dtype, non_blocking=True).unsqueeze(1)
                    o_v5_priv = torch.cat((o_v5_priv_raw, ep_lk_g), dim=1)
                else:
                    o_v5_priv = o_v5_priv_raw
                o_v5_act = tv5.apply_sim2real_obs_mask(o_v5_priv, v5_s2r)

                tm_v5_g = torch.from_numpy(tm_v5_np).to(device, non_blocking=True)
                if disable_reserve:
                    tm_v5_g[:, 18:24] = False
                if wait1_only:
                    tm_v5_g[:, 1:3] = False
                pm_v5_g = torch.from_numpy(pm_v5_np.view(np.int32)).to(device, non_blocking=True)
                cb_v5_g = torch.from_numpy(cb_v5_np.view(np.int64)).to(device, non_blocking=True)
                mi_g = torch.from_numpy(mids_np).to(device, non_blocking=True)
                aw_v5_g = torch.from_numpy(aw_v5_np).to(device, non_blocking=True)

                # Record P(PlaceFarm | legal) in R1..8
                r1_8_mask = active & aw_v5_np & (cur_r >= 1) & (cur_r <= 8)
                if r1_8_mask.any():
                    p_vals = _compute_p_place_farm_r1_8(v5_model, o_v5_act, h_v5, tm_v5_g, z_gpu, r1_8_mask, amp_dtype)
                    if p_vals.size > 0:
                        p_farm_r1_8_samples.append(p_vals)

                out_v5 = tv5.act_v5_batch(
                    model=v5_model,
                    env=env,
                    player_idx=v5_pi,
                    env_indices_np=None,
                    obs_actor_gpu=o_v5_act,
                    obs_priv_gpu=None,
                    tmask_gpu=tm_v5_g,
                    pmask_gpu=pm_v5_g,
                    place_bits_gpu=cb_v5_g,
                    map_ids_gpu=mi_g,
                    awake_mask_gpu=aw_v5_g,
                    awake_mask_cpu=aw_v5_np,
                    h=h_v5,
                    hc=None,
                    bit_masks_64=bit_masks_64,
                    bit_masks_24=bit_masks_24,
                    bit_masks_16=bit_masks_16,
                    oracle_static_keys=oracle_keys,
                    oracle_cand_xy=cand_xy_g,
                    static_map_grid=None,
                    z_gpu=z_gpu,
                    greedy=False,
                    compute_logp=False,
                    amp_dtype=amp_dtype,
                )
                h_v5 = out_v5["h"]
                at_v5, a1_v5, a2_v5 = out_v5["at_np"], out_v5["arg1_np"], out_v5["arg2_np"]

                act_aw = active & aw_v5_np
                for i in np.flatnonzero(act_aw):
                    ai = int(at_v5[i])
                    if ai == ACT_PLACE_FARM:
                        v5_place_f[i] += 1
                    elif ai == ACT_UPGRADE_P1 and _slot_is_farm(o_v5_f32[i], int(a1_v5[i])):
                        v5_upg_fp1[i] += 1

                # V4 side inference with matching RandLock mask
                o_v4_priv = torch.from_numpy(o_v4_u16).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
                o_v4_act = apply_v4_sim2real(tv5.v5_obs_to_v4_obs(o_v4_priv), v4_s2r)
                env.get_spatial_type_masks_into(v4_pi, v4_tm_np)
                lk_now = rlock.is_locked_now(cur_r)
                if lk_now.any() and v4_rlock_act_idx.size > 0:
                    v4_tm_np[np.flatnonzero(lk_now)[:, None], v4_rlock_act_idx[None, :]] = False
                v4_tm_g = torch.from_numpy(v4_tm_np).to(device, non_blocking=True)
                at4, ac4, af4, _, _, _, _, _, h_v4, _, _ = act_spatial_batch(
                    v4_model, env, v4_pi, None, o_v4_act, v4_tm_g, None, mi_g,
                    v4_k_table, h_v4, bit_masks_64, greedy=False, amp_dtype=amp_dtype,
                )

                if v5_is_p0:
                    at0, a10, a20 = at_v5, a1_v5, a2_v5
                    at1, a11, a21 = at4, ac4, af4
                else:
                    at0, a10, a20 = at4, ac4, af4
                    at1, a11, a21 = at_v5, a1_v5, a2_v5

                env.step_mixed_v4_v5_into_bf16(
                    v5_is_p0, (not v5_is_p0),
                    at0, a10, a20,
                    at1, a11, a21,
                    obs0_np, tm0_np, pm0_np,
                    obs1_np, tm1_np, pm1_np,
                    rew_np, done_np, rnd_np, win_np,
                    aw0_np, aw1_np,
                    place_mode="oracle_ptr",
                    cand_bits_p0=cand0_np,
                    cand_bits_p1=cand1_np,
                    map_ids=mids_np,
                )

                done_mask = done_np > 0.5
                if done_mask.any():
                    just_done = done_mask & (~finished)
                    for i in np.flatnonzero(just_done):
                        finished[i] = True
                        wc = int(win_np[i])
                        v5_wc = wc if v5_is_p0 else -wc
                        sc = 1.0 if v5_wc > 0 else (0.0 if v5_wc < 0 else 0.5)
                        records.append(
                            {
                                "seed": int(cur_seed + i),
                                "v5_seat": v5_pi,
                                "score": sc,
                                "round": int(rnd_np[i]),
                                "v5_has_farm": bool(v5_max_f[i] > 0 or v5_place_f[i] > 0),
                                "v5_max_farms": int(v5_max_f[i]),
                                "v5_max_20": int(v5_max_20[i]),
                                "v5_max_30": int(v5_max_30[i]),
                                "v5_max_40": int(v5_max_40[i]),
                                "v5_upg_farm_p1": int(v5_upg_fp1[i]),
                                "v5_place_farm": int(v5_place_f[i]),
                                "v4_has_farm": bool(v4_max_f[i] > 0),
                                "v4_max_farms": int(v4_max_f[i]),
                                "v4_max_20": int(v4_max_20[i]),
                            }
                        )
                    d_gpu = torch.from_numpy(done_mask).to(device)
                    h_v5[:, d_gpu, :] = 0.0
                    h_v4[:, d_gpu, :] = 0.0

            del env

    comp = len(records)
    wins = sum(1 for r in records if r["score"] == 1.0)
    draws = sum(1 for r in records if r["score"] == 0.5)
    losses = sum(1 for r in records if r["score"] == 0.0)
    wr, w_lo, w_hi = wilson_ci(wins + 0.5 * draws, comp)
    paired_ci = _paired_bootstrap_ci(records, seed=seed_base + 199)
    p0_recs = [r["score"] for r in records if r["v5_seat"] == 0]
    p1_recs = [r["score"] for r in records if r["v5_seat"] == 1]
    r_arr = np.asarray([r["round"] for r in records], dtype=np.float64)
    p_all = np.concatenate(p_farm_r1_8_samples) if p_farm_r1_8_samples else np.empty((0,), dtype=np.float64)
    return {
        "opponent": "v4_macro_v1",
        "protocol": "locked_randlock_U14_26_ep_locked_1.0_mirrored",
        "games": int(comp),
        "wins": int(wins),
        "draws": int(draws),
        "losses": int(losses),
        "wdl": f"{wins}-{draws}-{losses}",
        "score_pct": round(100.0 * wr, 2),
        "paired_boot_ci95_pct": [paired_ci["ci95_lo_pct"], paired_ci["ci95_hi_pct"]],
        "wilson_ci95_pct": [round(100.0 * w_lo, 2), round(100.0 * w_hi, 2)],
        "v5_as_p0_wr_pct": round(100.0 * float(np.mean(p0_recs)), 2) if p0_recs else 0.0,
        "v5_as_p1_wr_pct": round(100.0 * float(np.mean(p1_recs)), 2) if p1_recs else 0.0,
        "avg_round": round(float(r_arr.mean()), 2) if comp > 0 else 0.0,
        "r20_pct": round(100.0 * float(np.mean(r_arr >= 20.0)), 2) if comp > 0 else 0.0,
        "farm_pct": round(100.0 * float(np.mean([r["v5_has_farm"] for r in records])), 2) if comp > 0 else 0.0,
        "max_farms": round(float(np.mean([r["v5_max_farms"] for r in records])), 3) if comp > 0 else 0.0,
        "upg_farm_p1": round(float(np.mean([r["v5_upg_farm_p1"] for r in records])), 3) if comp > 0 else 0.0,
        "max_20_farms": round(float(np.mean([r["v5_max_20"] for r in records])), 3) if comp > 0 else 0.0,
        "max_30_farms": round(float(np.mean([r["v5_max_30"] for r in records])), 3) if comp > 0 else 0.0,
        "max_40_farms": round(float(np.mean([r["v5_max_40"] for r in records])), 3) if comp > 0 else 0.0,
        "place_farm_per_game": round(float(np.mean([r["v5_place_farm"] for r in records])), 3) if comp > 0 else 0.0,
        "v4_opp_farm_pct": round(100.0 * float(np.mean([r["v4_has_farm"] for r in records])), 2) if comp > 0 else 0.0,
        "v4_opp_max_farms": round(float(np.mean([r["v4_max_farms"] for r in records])), 3) if comp > 0 else 0.0,
        "v4_opp_max_20_farms": round(float(np.mean([r["v4_max_20"] for r in records])), 3) if comp > 0 else 0.0,
        "p_place_farm_legal_r1_8": {
            "mean": round(float(p_all.mean()), 6) if p_all.size > 0 else 0.0,
            "median": round(float(np.median(p_all)), 6) if p_all.size > 0 else 0.0,
            "p90": round(float(np.percentile(p_all, 90)), 6) if p_all.size > 0 else 0.0,
            "n_steps": int(p_all.size),
        },
        "_p_samples": p_all,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase B2 Locked Farming Discovery Gate Evaluator")
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=100)
    ap.add_argument("--out-json", default="logs/r10_probes/phase_b2_farming_discovery.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    sim_hash_val = str(btdb_env.sim_hash(DATA_DIR, [OFFSIDE_MAP]))

    v4_path = REPO_ROOT / "checkpoints_r10_probes/v4_farm_pressure_pool/v4_macro_v1.pt"
    v4_model, v4_ckpt = load_spatial_model(
        str(v4_path), device, expected_sim_hash=sim_hash_val, allow_hash_mismatch=True
    )
    v4_model = v4_model.to(device=device, dtype=amp_dtype).eval()
    if device.type == "cuda":
        v4_model.gru.flatten_parameters()

    baseline_g2_s1_bias4 = _inspect_bias4(REPO_ROOT / "checkpoints_v5_nash_psro_r8/v5_psro_g2_s1/latest.pt")

    arm_specs = [
        (
            "b2_warm_eps003",
            REPO_ROOT / "checkpoints_r10_probes/b2_warm_eps003/latest.pt",
            REPO_ROOT / "checkpoints_r10_probes/b2_warm_eps003/train_metrics.jsonl",
            REPO_ROOT / "logs/r10_probes/b2_warm_eps003.log",
        ),
        (
            "b2_fresh_eps002",
            REPO_ROOT / "checkpoints_r10_probes/b2_fresh_eps002/latest.pt",
            REPO_ROOT / "checkpoints_r10_probes/b2_fresh_eps002/train_metrics.jsonl",
            REPO_ROOT / "logs/r10_probes/b2_fresh_eps002.log",
        ),
    ]

    arms_out: Dict[str, Any] = {}
    any_pass = False
    all_fail_lt_03 = True

    for idx, (arm_name, ckpt_path, jsonl_path, log_path) in enumerate(arm_specs):
        print(f"[{_utc_now()}][PhaseB2-Eval] Evaluating {arm_name} ({ckpt_path})...", flush=True)
        bias_info = _inspect_bias4(ckpt_path)
        train_prog = _parse_training_progression(jsonl_path, log_path)

        v5_model, v5_ckpt = tv5.load_v5_model(
            str(ckpt_path), device, expected_sim_hash=sim_hash_val, allow_hash_mismatch=True
        )
        v5_model = v5_model.to(device=device, dtype=amp_dtype).eval()
        if device.type == "cuda":
            v5_model.gru.flatten_parameters()
        v5_meta = {
            "update": int(v5_ckpt.get("update", -1)),
            "strategy_z": str(v5_ckpt.get("strategy_z", "")),
            "disable_reserve": bool(v5_ckpt.get("disable_reserve", True)),
            "wait1_only": bool(v5_ckpt.get("wait1_only", False)),
        }

        gm_res = eval_locked_vs_grandmaster(
            v5_model, v5_meta, device, amp_dtype,
            n_games=int(args.games), batch_size=int(args.batch_size), seed_base=220001 + idx * 1000,
        )
        v4_res = eval_locked_vs_v4_macro(
            v5_model, v5_meta, v4_model, device, amp_dtype,
            n_seeds=int(args.games) // 2, batch_size=int(args.batch_size), seed_base=230001 + idx * 1000,
        )

        p_pooled = np.concatenate([gm_res.pop("_p_samples"), v4_res.pop("_p_samples")])
        p_pooled_stats = {
            "mean": round(float(p_pooled.mean()), 6) if p_pooled.size > 0 else 0.0,
            "median": round(float(np.median(p_pooled)), 6) if p_pooled.size > 0 else 0.0,
            "p90": round(float(np.percentile(p_pooled, 90)), 6) if p_pooled.size > 0 else 0.0,
            "n_steps": int(p_pooled.size),
        }

        pooled_upg = round(0.5 * (gm_res["upg_farm_p1"] + v4_res["upg_farm_p1"]), 3)
        pooled_20 = round(0.5 * (gm_res["max_20_farms"] + v4_res["max_20_farms"]), 3)
        arm_pass = (
            (gm_res["upg_farm_p1"] >= 1.5 and gm_res["max_20_farms"] >= 0.7)
            or (v4_res["upg_farm_p1"] >= 1.5 and v4_res["max_20_farms"] >= 0.7)
            or (pooled_upg >= 1.5 and pooled_20 >= 0.7)
        )
        arm_fail_lt_03 = (gm_res["upg_farm_p1"] < 0.3 and v4_res["upg_farm_p1"] < 0.3)
        any_pass = any_pass or arm_pass
        all_fail_lt_03 = all_fail_lt_03 and arm_fail_lt_03

        arms_out[arm_name] = {
            "bias_inspection": bias_info,
            "training_progression": train_prog,
            "eval_grandmaster": gm_res,
            "eval_v4_macro_v1": v4_res,
            "pooled_p_place_farm_legal_r1_8": p_pooled_stats,
            "pooled_upg_farm_p1": pooled_upg,
            "pooled_max_20_farms": pooled_20,
            "passes_gate": bool(arm_pass),
            "below_03_fail_floor": bool(arm_fail_lt_03),
        }

        print(
            f"  -> {arm_name}: bias[4]={bias_info['actor_type_bias_4']:+.4f} (rank {bias_info['bias_4_rank_of_52']}/52) "
            f"| P(PlaceFarm|legal,R1-8)={100.0*p_pooled_stats['mean']:.3f}% "
            f"| vs GM: {gm_res['score_pct']:.2f}% ({gm_res['wdl']}) AvgR={gm_res['avg_round']:.1f} Farm={gm_res['farm_pct']:.1f}% UpgFP1={gm_res['upg_farm_p1']:.3f} Max20={gm_res['max_20_farms']:.3f} "
            f"| vs v4_macro: {v4_res['score_pct']:.2f}% ({v4_res['wdl']}) AvgR={v4_res['avg_round']:.1f} Farm={v4_res['farm_pct']:.1f}% UpgFP1={v4_res['upg_farm_p1']:.3f} Max20={v4_res['max_20_farms']:.3f}",
            flush=True,
        )

    if any_pass:
        verdict = "PASS"
        recommendation = "Promote passing arm to Phase C RandLock training."
    elif all_fail_lt_03:
        verdict = "FAIL"
        recommendation = "Both arms < 0.3 UpgFarmP1/g -> pivot directly to R5-R7 Early-Farm Fork Annealing."
    else:
        verdict = "PARTIAL_FAIL"
        recommendation = "Partial farm discovery (0.3..1.5 UpgFarmP1/g), below >=1.5 & >=0.7 2-0+ gate -> pivot to R5-R7 Early-Farm Fork Annealing."

    payload = {
        "timestamp_utc": _utc_now(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "sim_hash": sim_hash_val,
        "protocol": {
            "games_per_opponent": int(args.games),
            "rand_lock": "U[14..26] (+Blimps), 100% ep_locked=1.0",
            "temperature": 1.0,
            "sim2real": True,
            "map": OFFSIDE_MAP,
        },
        "gate_thresholds": {
            "pass_upg_farm_p1_ge": 1.5,
            "pass_max_20_farms_ge": 0.7,
            "hard_fail_upg_farm_p1_lt": 0.3,
        },
        "baseline_v5_psro_g2_s1_bias4": baseline_g2_s1_bias4,
        "arms": arms_out,
        "verdict": verdict,
        "recommendation": recommendation,
    }

    out_p = REPO_ROOT / args.out_json
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[{_utc_now()}][PhaseB2-Eval] Saved -> {out_p} | Verdict={verdict}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
