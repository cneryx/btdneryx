"""
R7 Cheap Diagnostic #3 — Frozen-Policy Monte-Carlo Critic Refit on `v5_3c`
(`scripts/diag_r7_critic_refit.py`).

Loads `checkpoints_phase3c/v5_3c_sparring/latest.pt` (allow_hash_mismatch=True, sim2real=True),
freezes 100% of actor parameters (strictly asserting max(|actor_after - actor_before|) == 0.0),
and refits ONLY the privileged `separate_gru` critic on exact complete-episode Monte-Carlo
terminal outcomes (BCE [0, 1], gamma=1.0, gae_lambda=1.0) collected against a wide 6-opponent
pool including exploiters:
  Train pool:
    1. v4_macro_v1       (checkpoints_macro_v1/v4_macro_v1/spatial_latest.pt)
    2. c2_a_lam095       (checkpoints_phase2_c2/c2_a_lam095/spatial_latest.pt)
    3. c3_t256_fork25    (checkpoints_phase2_c3/c3_t256_fork25/spatial_latest.pt)
    4. exp_v4_vs_v5_3c   (checkpoints_phase3c/exp_v4_vs_v5_3c/spatial_latest.pt)
    5. v5_3b_search      (checkpoints_phase3b/v5_mw_search_fork25/latest.pt)
    6. self_play         (frozen v5_3c)

Strictly held-out evaluation (seeds 101001..101120 NEVER used in training, plus 2 strictly
held-out exploiters NEVER seen during critic refit):
  - Held-out exploiters: `c3_post_e2_cross_t256` AND `exp_e2_cross_vs_s2_stage2`
  - R6 probe opponents:  `v4_macro_v1`, `c3_t256_fork25`, `exp_v4_vs_v5_3c`

Evaluates BEFORE vs AFTER critic refit on the EXACT SAME frozen-actor trajectories:
  A. Held-out R5-R9 calibration: mean |V - WR| (R=8 ground-truth rollouts/root), bias, Brier, BCE
  B. Held-out forced-action probe (exact R6 categories, R=4 CRN pairs/root): strictly ALIVE-ONLY
     r(dV_1, dWR) and r(dV_5, dWR) (NEVER substituting term_score!).

Pass targets:
  - Held-out R5-R9 mean |V - WR| <= 0.15
  - Alive-only r(dV, dWR) >= 0.30

Outputs under `logs/r7_diagnostics/`:
  - `critic_refit_report.md`
  - `critic_refit_report.json`
  - `critic_refit_calib_roots.jsonl`
  - `critic_refit_probe_roots.jsonl`
"""

from __future__ import annotations

import argparse
import collections
import copy
import datetime as _dt
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("RAYON_NUM_THREADS", str(max(1, (os.cpu_count() or 12) - 1)))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import btdb_env
from rl.train_spatial import (
    SPATIAL_NUM_TYPES,
    SPATIAL_WORDS,
    V4_OBS_DIM,
    SpatialDFAGruPolicy,
    act_spatial_batch,
    apply_sim2real_obs_mask as apply_v4_sim2real,
    build_sim2real_obs_mask as build_v4_sim2real_mask,
    load_spatial_model,
)
from rl.train_v5 import (
    NUM_TOWER_SLOTS,
    OWN_TOWERS_END,
    OWN_TOWERS_START,
    TOWER_FEAT_DIM,
    V5_ACTION_NAMES,
    V5_NUM_PTR_TYPES,
    V5_NUM_TYPES,
    V5_OBS_DIM,
    v5_obs_to_v4_obs,
    V5_ORACLE_K_DEFAULT,
    V5_PTR_TYPE_START,
    V5DFAGruPolicy,
    _is_critic_param,
    _make_adamw_groups,
    _make_bit_masks_16,
    _make_bit_masks_24,
    _make_bit_masks_64,
    act_v5_batch,
    apply_sim2real_obs_mask as apply_v5_sim2real,
    build_sim2real_obs_mask as build_v5_sim2real_mask,
    load_v5_model,
)
from scripts.eval_teacher_transfer import git_short_rev, sha256_file
from scripts.probe_v5_3c_forced_actions import (
    _act_v4_crn_step,
    _act_v5_crn_step,
    _bootstrap_mean_ci,
    _gumbel_noise,
    _pearson_and_spearman,
    _select_best_oracle_cand,
    _select_best_ptr_slot,
)
from scripts.run_v4_rush_lock_probe import (
    EXPECTED_SIM_HASH,
    HASH_V2026_3,
    HASH_V2026_4,
    _verify_env_v2026_5,
)

DATA_DIR = "data"
MAP_PATH = "data/maps/offside.toml"
LOG_DIR = REPO_ROOT / "logs" / "r7_diagnostics"
CKPT_OUT_DIR = REPO_ROOT / "checkpoints_r7_diag" / "v5_3c_critic_refit"

FRAME_SKIP = 6
MAX_TICKS = 24000
BOOT_RESAMPLES = 5000

V5_3C_CKPT = REPO_ROOT / "checkpoints_phase3c/v5_3c_sparring/latest.pt"

TRAIN_POOL_SPECS: List[Dict[str, Any]] = [
    {"name": "v4_macro_v1", "kind": "v4", "path": REPO_ROOT / "checkpoints_macro_v1/v4_macro_v1/spatial_latest.pt", "hash": HASH_V2026_3},
    {"name": "c2_a_lam095", "kind": "v4", "path": REPO_ROOT / "checkpoints_phase2_c2/c2_a_lam095/spatial_latest.pt", "hash": HASH_V2026_4},
    {"name": "c3_t256_fork25", "kind": "v4", "path": REPO_ROOT / "checkpoints_phase2_c3/c3_t256_fork25/spatial_latest.pt", "hash": HASH_V2026_4},
    {"name": "exp_v4_vs_v5_3c", "kind": "v4", "path": REPO_ROOT / "checkpoints_phase3c/exp_v4_vs_v5_3c/spatial_latest.pt", "hash": HASH_V2026_4},
    {"name": "v5_3b_search", "kind": "v5", "path": REPO_ROOT / "checkpoints_phase3b/v5_mw_search_fork25/latest.pt", "hash": HASH_V2026_4},
    {"name": "self_play", "kind": "v5_self", "path": V5_3C_CKPT, "hash": HASH_V2026_4},
]

EVAL_OPPONENT_SPECS: List[Dict[str, Any]] = [
    {"name": "v4_macro_v1", "held_out_opp": False, "r6_opp": True, "path": REPO_ROOT / "checkpoints_macro_v1/v4_macro_v1/spatial_latest.pt", "hash": HASH_V2026_3},
    {"name": "c3_t256_fork25", "held_out_opp": False, "r6_opp": True, "path": REPO_ROOT / "checkpoints_phase2_c3/c3_t256_fork25/spatial_latest.pt", "hash": HASH_V2026_4},
    {"name": "exp_v4_vs_v5_3c", "held_out_opp": False, "r6_opp": True, "path": REPO_ROOT / "checkpoints_phase3c/exp_v4_vs_v5_3c/spatial_latest.pt", "hash": HASH_V2026_4},
    {"name": "c3_post_e2_cross_t256", "held_out_opp": True, "r6_opp": False, "path": REPO_ROOT / "checkpoints_phase2_c3/c3_post_e2_cross_t256/spatial_latest.pt", "hash": HASH_V2026_4},
    {"name": "exp_e2_cross_vs_s2_stage2", "held_out_opp": True, "r6_opp": False, "path": REPO_ROOT / "checkpoints_v4_rushlock/exp_e2_cross_vs_s2_stage2_unlocked/spatial_latest.pt", "hash": EXPECTED_SIM_HASH},
]

PROBE_SEEDS = list(range(101001, 101121))  # Exact 120 seeds from logs/r6_forced_action_probe/roots.jsonl
TRAIN_SEED_BASE = 205001


def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _log(msg: str) -> None:
    line = f"[{_utc_now()}][Diag3] {msg}"
    print(line, flush=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with open(LOG_DIR / "diag3_critic_refit.log", "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


# =============================================================================
# Full-Episode Monte-Carlo Trajectory Collection & Critic-Only Packed BPTT
# =============================================================================

@dataclass
class EpisodeCritTraj:
    opp_name: str
    obs_awake_bf16: torch.Tensor  # (L_awake, V5_OBS_DIM) bfloat16 on CPU
    outcome: float                # 1.0 win, 0.5 draw, 0.0 loss
    term_round: int


@torch.no_grad()
def _collect_mc_episodes_vs_v4(
    opp_name: str,
    v5_actor: V5DFAGruPolicy,
    v4_opp: SpatialDFAGruPolicy,
    n_envs: int,
    seed: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    v5_s2r: torch.Tensor,
    v4_s2r: torch.Tensor,
    bm64: torch.Tensor,
    bm24: torch.Tensor,
    bm16: torch.Tensor,
) -> List[EpisodeCritTraj]:
    env = btdb_env.VecOffsideEnv(
        DATA_DIR, n_envs, FRAME_SKIP, MAX_TICKS, 0, 0.0, False, [MAP_PATH], 0, True, False, seed
    )
    env.set_disable_reserve(True)
    env.set_wait1_only(False)

    sp_tab = torch.from_numpy(env.map_spatial_table()).to(device, dtype=amp_dtype)
    v4_k_tab = v4_opp.encode_coarse_table(sp_tab).contiguous()
    cf_np, cxy_np = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
    oracle_keys = v5_actor.encode_oracle_static_keys(torch.from_numpy(cf_np).to(device, dtype=amp_dtype))
    cand_xy_g = torch.from_numpy(cxy_np).to(device, dtype=torch.float32)

    o0_np = np.empty((n_envs, V5_OBS_DIM), dtype=np.uint16)
    tm0_np = np.empty((n_envs, V5_NUM_TYPES), dtype=np.bool_)
    pm0_np = np.empty((n_envs, V5_NUM_PTR_TYPES), dtype=np.uint32)
    o1_np = np.empty((n_envs, V5_OBS_DIM), dtype=np.uint16)
    tm1_np = np.empty((n_envs, V5_NUM_TYPES), dtype=np.bool_)
    pm1_np = np.empty((n_envs, V5_NUM_PTR_TYPES), dtype=np.uint32)
    c0_np = np.empty((n_envs, 3, 2), dtype=np.uint64)
    c1_np = np.empty((n_envs, 3, 2), dtype=np.uint64)
    v4_tm_np = np.empty((n_envs, SPATIAL_NUM_TYPES), dtype=np.bool_)
    rew_np = np.empty((n_envs,), dtype=np.float32)
    done_np = np.empty((n_envs,), dtype=np.float32)
    rnd_np = np.empty((n_envs,), dtype=np.int32)
    win_np = np.empty((n_envs,), dtype=np.int32)
    aw0_np = np.ones((n_envs,), dtype=np.uint8)
    aw1_np = np.ones((n_envs,), dtype=np.uint8)
    mids_np = np.empty((n_envs,), dtype=np.int64)

    env.reset_v5_into_bf16(
        o0_np, tm0_np, pm0_np, place_mode="oracle_ptr", cand_bits_p0=c0_np,
        obs_p1=o1_np, type_mask_p1=tm1_np, ptr_mask_p1=pm1_np, cand_bits_p1=c1_np, map_ids=mids_np,
    )
    h0 = v5_actor.init_hidden(n_envs, device, dtype=amp_dtype)
    h1 = v4_opp.init_hidden(n_envs, device, dtype=amp_dtype)

    finished = np.zeros(n_envs, dtype=bool)
    ep_obs_lists: List[List[np.ndarray]] = [[] for _ in range(n_envs)]
    outcomes = np.full(n_envs, 0.5, dtype=np.float32)
    term_rounds = np.ones(n_envs, dtype=np.int32)

    max_steps = (MAX_TICKS // FRAME_SKIP) + 16
    for _step in range(max_steps):
        if finished.all():
            break
        aw0_b = aw0_np > 0
        rec_idx = np.flatnonzero((~finished) & aw0_b)
        if rec_idx.size > 0:
            for i in rec_idx.tolist():
                ep_obs_lists[i].append(o0_np[i].copy())

        o0_priv = torch.from_numpy(o0_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
        o1_priv = torch.from_numpy(o1_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
        mi_g = torch.from_numpy(mids_np).to(device, non_blocking=True)
        o0_act = apply_v5_sim2real(o0_priv, v5_s2r)
        o1_act = apply_v4_sim2real(v5_obs_to_v4_obs(o1_priv), v4_s2r)

        tm0_g = torch.from_numpy(tm0_np).to(device, non_blocking=True)
        pm0_g = torch.from_numpy(pm0_np.view(np.int32)).to(device, non_blocking=True)
        pb0_g = torch.from_numpy(c0_np.view(np.int64)).to(device, non_blocking=True)
        aw0_g = torch.from_numpy(aw0_b).to(device, non_blocking=True)

        out5 = act_v5_batch(
            model=v5_actor, env=env, player_idx=0, env_indices_np=None,
            obs_actor_gpu=o0_act, obs_priv_gpu=None, tmask_gpu=tm0_g, pmask_gpu=pm0_g,
            place_bits_gpu=pb0_g, map_ids_gpu=mi_g, awake_mask_gpu=aw0_g, awake_mask_cpu=aw0_b,
            h=h0, hc=None, bit_masks_64=bm64, bit_masks_24=bm24, bit_masks_16=bm16,
            oracle_static_keys=oracle_keys, oracle_cand_xy=cand_xy_g,
            greedy=False, compute_logp=False, amp_dtype=amp_dtype,
        )
        h0 = out5["h"]

        env.get_spatial_type_masks_into(1, v4_tm_np)
        v4_tm_g = torch.from_numpy(v4_tm_np).to(device, non_blocking=True)
        at4, ac4, af4, _, _, _, _, _, h1, _, _ = act_spatial_batch(
            v4_opp, env, 1, None, o1_act, v4_tm_g, None, mi_g,
            v4_k_tab, h1, bm64, greedy=False, amp_dtype=amp_dtype,
        )

        env.step_mixed_v4_v5_into_bf16(
            True, False,
            out5["at_np"], out5["arg1_np"], out5["arg2_np"],
            at4, ac4, af4,
            o0_np, tm0_np, pm0_np, o1_np, tm1_np, pm1_np,
            rew_np, done_np, rnd_np, win_np, aw0_np, aw1_np,
            place_mode="oracle_ptr", cand_bits_p0=c0_np, cand_bits_p1=c1_np, map_ids=mids_np,
        )
        d_mask = done_np > 0.5
        if d_mask.any():
            just = d_mask & (~finished)
            for i in np.flatnonzero(just).tolist():
                finished[i] = True
                wc = int(win_np[i])
                outcomes[i] = 1.0 if wc > 0 else (0.0 if wc < 0 else 0.5)
                term_rounds[i] = int(rnd_np[i])
            dg = torch.from_numpy(d_mask).to(device)
            h0[:, dg, :] = 0.0
            h1[:, dg, :] = 0.0

    trajs: List[EpisodeCritTraj] = []
    for i in range(n_envs):
        if len(ep_obs_lists[i]) > 0:
            arr = np.stack(ep_obs_lists[i], axis=0)
            trajs.append(
                EpisodeCritTraj(
                    opp_name=opp_name,
                    obs_awake_bf16=torch.from_numpy(arr).view(torch.bfloat16),
                    outcome=float(outcomes[i]),
                    term_round=int(term_rounds[i]),
                )
            )
    return trajs


@torch.no_grad()
def _collect_mc_episodes_vs_v5(
    opp_name: str,
    v5_actor: V5DFAGruPolicy,
    v5_opp: V5DFAGruPolicy,
    n_envs: int,
    seed: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    v5_s2r: torch.Tensor,
    bm64: torch.Tensor,
    bm24: torch.Tensor,
    bm16: torch.Tensor,
    dual_p1: bool = False,
) -> List[EpisodeCritTraj]:
    env = btdb_env.VecOffsideEnv(
        DATA_DIR, n_envs, FRAME_SKIP, MAX_TICKS, 0, 0.0, False, [MAP_PATH], 0, True, False, seed
    )
    env.set_disable_reserve(True)
    env.set_wait1_only(False)

    cf_np, cxy_np = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
    cf_g = torch.from_numpy(cf_np).to(device, dtype=amp_dtype)
    ok0 = v5_actor.encode_oracle_static_keys(cf_g)
    ok1 = ok0 if (v5_opp is v5_actor) else v5_opp.encode_oracle_static_keys(cf_g)
    cand_xy_g = torch.from_numpy(cxy_np).to(device, dtype=torch.float32)

    o0_np = np.empty((n_envs, V5_OBS_DIM), dtype=np.uint16)
    tm0_np = np.empty((n_envs, V5_NUM_TYPES), dtype=np.bool_)
    pm0_np = np.empty((n_envs, V5_NUM_PTR_TYPES), dtype=np.uint32)
    o1_np = np.empty((n_envs, V5_OBS_DIM), dtype=np.uint16)
    tm1_np = np.empty((n_envs, V5_NUM_TYPES), dtype=np.bool_)
    pm1_np = np.empty((n_envs, V5_NUM_PTR_TYPES), dtype=np.uint32)
    c0_np = np.empty((n_envs, 3, 2), dtype=np.uint64)
    c1_np = np.empty((n_envs, 3, 2), dtype=np.uint64)
    rew_np = np.empty((n_envs,), dtype=np.float32)
    done_np = np.empty((n_envs,), dtype=np.float32)
    rnd_np = np.empty((n_envs,), dtype=np.int32)
    win_np = np.empty((n_envs,), dtype=np.int32)
    aw0_np = np.ones((n_envs,), dtype=np.uint8)
    aw1_np = np.ones((n_envs,), dtype=np.uint8)
    dt0_np = np.ones((n_envs,), dtype=np.uint8)
    dt1_np = np.ones((n_envs,), dtype=np.uint8)
    mids_np = np.empty((n_envs,), dtype=np.int64)

    env.reset_v5_into_bf16(
        o0_np, tm0_np, pm0_np, place_mode="oracle_ptr", cand_bits_p0=c0_np,
        obs_p1=o1_np, type_mask_p1=tm1_np, ptr_mask_p1=pm1_np, cand_bits_p1=c1_np, map_ids=mids_np,
    )
    h0 = v5_actor.init_hidden(n_envs, device, dtype=amp_dtype)
    h1 = v5_opp.init_hidden(n_envs, device, dtype=amp_dtype)

    finished = np.zeros(n_envs, dtype=bool)
    ep_obs0: List[List[np.ndarray]] = [[] for _ in range(n_envs)]
    ep_obs1: List[List[np.ndarray]] = [[] for _ in range(n_envs)]
    outcomes = np.full(n_envs, 0.5, dtype=np.float32)
    term_rounds = np.ones(n_envs, dtype=np.int32)

    max_steps = (MAX_TICKS // FRAME_SKIP) + 16
    for _step in range(max_steps):
        if finished.all():
            break
        aw0_b = aw0_np > 0
        aw1_b = aw1_np > 0
        for i in np.flatnonzero((~finished) & aw0_b).tolist():
            ep_obs0[i].append(o0_np[i].copy())
        if dual_p1:
            for i in np.flatnonzero((~finished) & aw1_b).tolist():
                ep_obs1[i].append(o1_np[i].copy())

        o0_priv = torch.from_numpy(o0_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
        o1_priv = torch.from_numpy(o1_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
        mi_g = torch.from_numpy(mids_np).to(device, non_blocking=True)
        o0_act = apply_v5_sim2real(o0_priv, v5_s2r)
        o1_act = apply_v5_sim2real(o1_priv, v5_s2r)

        out0 = act_v5_batch(
            model=v5_actor, env=env, player_idx=0, env_indices_np=None,
            obs_actor_gpu=o0_act, obs_priv_gpu=None,
            tmask_gpu=torch.from_numpy(tm0_np).to(device, non_blocking=True),
            pmask_gpu=torch.from_numpy(pm0_np.view(np.int32)).to(device, non_blocking=True),
            place_bits_gpu=torch.from_numpy(c0_np.view(np.int64)).to(device, non_blocking=True),
            map_ids_gpu=mi_g, awake_mask_gpu=torch.from_numpy(aw0_b).to(device, non_blocking=True),
            awake_mask_cpu=aw0_b, h=h0, hc=None, bit_masks_64=bm64, bit_masks_24=bm24, bit_masks_16=bm16,
            oracle_static_keys=ok0, oracle_cand_xy=cand_xy_g, greedy=False, compute_logp=False, amp_dtype=amp_dtype,
        )
        out1 = act_v5_batch(
            model=v5_opp, env=env, player_idx=1, env_indices_np=None,
            obs_actor_gpu=o1_act, obs_priv_gpu=None,
            tmask_gpu=torch.from_numpy(tm1_np).to(device, non_blocking=True),
            pmask_gpu=torch.from_numpy(pm1_np.view(np.int32)).to(device, non_blocking=True),
            place_bits_gpu=torch.from_numpy(c1_np.view(np.int64)).to(device, non_blocking=True),
            map_ids_gpu=mi_g, awake_mask_gpu=torch.from_numpy(aw1_b).to(device, non_blocking=True),
            awake_mask_cpu=aw1_b, h=h1, hc=None, bit_masks_64=bm64, bit_masks_24=bm24, bit_masks_16=bm16,
            oracle_static_keys=ok1, oracle_cand_xy=cand_xy_g, greedy=False, compute_logp=False, amp_dtype=amp_dtype,
        )
        h0 = out0["h"]
        h1 = out1["h"]

        env.step_v5_into_bf16(
            out0["at_np"], out0["arg1_np"], out0["arg2_np"],
            out1["at_np"], out1["arg1_np"], out1["arg2_np"],
            o0_np, tm0_np, pm0_np, rew_np, done_np, rnd_np, win_np, aw0_np, dt0_np,
            obs_p1=o1_np, type_mask_p1=tm1_np, ptr_mask_p1=pm1_np, awake_p1=aw1_np, dt_p1=dt1_np,
            place_mode="oracle_ptr", cand_bits_p0=c0_np, cand_bits_p1=c1_np, map_ids=mids_np,
        )
        d_mask = done_np > 0.5
        if d_mask.any():
            just = d_mask & (~finished)
            for i in np.flatnonzero(just).tolist():
                finished[i] = True
                wc = int(win_np[i])
                outcomes[i] = 1.0 if wc > 0 else (0.0 if wc < 0 else 0.5)
                term_rounds[i] = int(rnd_np[i])
            dg = torch.from_numpy(d_mask).to(device)
            h0[:, dg, :] = 0.0
            h1[:, dg, :] = 0.0

    trajs: List[EpisodeCritTraj] = []
    for i in range(n_envs):
        if len(ep_obs0[i]) > 0:
            trajs.append(
                EpisodeCritTraj(
                    opp_name=opp_name,
                    obs_awake_bf16=torch.from_numpy(np.stack(ep_obs0[i], axis=0)).view(torch.bfloat16),
                    outcome=float(outcomes[i]),
                    term_round=int(term_rounds[i]),
                )
            )
        if dual_p1 and len(ep_obs1[i]) > 0:
            trajs.append(
                EpisodeCritTraj(
                    opp_name=opp_name,
                    obs_awake_bf16=torch.from_numpy(np.stack(ep_obs1[i], axis=0)).view(torch.bfloat16),
                    outcome=float(1.0 - outcomes[i]),
                    term_round=int(term_rounds[i]),
                )
            )
    return trajs


def _pack_episodes_for_critic(
    trajs: Sequence[EpisodeCritTraj],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Packs full complete episodes sorted by descending awake length for zero-truncation PackedSequence critic BPTT."""
    sorted_tr = sorted(trajs, key=lambda tr: int(tr.obs_awake_bf16.shape[0]), reverse=True)
    B = len(sorted_tr)
    lengths = [int(tr.obs_awake_bf16.shape[0]) for tr in sorted_tr]
    max_len = lengths[0]
    obs_pad = torch.zeros((max_len, B, V5_OBS_DIM), dtype=torch.bfloat16)
    tgt_pad = torch.zeros((max_len, B), dtype=torch.float32)
    for bi, tr in enumerate(sorted_tr):
        L_i = lengths[bi]
        obs_pad[:L_i, bi, :] = tr.obs_awake_bf16
        tgt_pad[:L_i, bi] = float(tr.outcome)

    packed_obs = nn.utils.rnn.pack_padded_sequence(obs_pad, lengths, batch_first=False, enforce_sorted=True)
    packed_tgt = nn.utils.rnn.pack_padded_sequence(tgt_pad, lengths, batch_first=False, enforce_sorted=True)
    return (
        packed_obs.data.to(device, non_blocking=True),
        packed_obs.batch_sizes.cpu(),
        packed_tgt.data.to(device, non_blocking=True),
        B,
    )


def _eval_critic_bce_on_trajs(
    model: V5DFAGruPolicy,
    trajs: Sequence[EpisodeCritTraj],
    device: torch.device,
    mb_size: int = 64,
) -> Dict[str, float]:
    model.eval()
    tot_bce = 0.0
    tot_brier = 0.0
    tot_abs = 0.0
    tot_tok = 0
    with torch.no_grad():
        for i in range(0, len(trajs), mb_size):
            chunk = trajs[i : i + mb_size]
            obs_p, bs_cpu, tgt_p, B = _pack_episodes_for_critic(chunk, device)
            hc0 = torch.zeros((1, B, model.gru_dim), dtype=torch.float32, device=device)
            raw_v = model.forward_critic_packed(obs_p, bs_cpu, hc0, use_bf16=(device.type == "cuda")).float()
            prob = torch.sigmoid(raw_v)
            bce = F.binary_cross_entropy_with_logits(raw_v, tgt_p, reduction="sum").item()
            brier = (prob - tgt_p).pow(2).sum().item()
            abse = (prob - tgt_p).abs().sum().item()
            n_tok = int(tgt_p.numel())
            tot_bce += bce
            tot_brier += brier
            tot_abs += abse
            tot_tok += n_tok
    return {
        "bce": round(tot_bce / max(tot_tok, 1), 5),
        "brier": round(tot_brier / max(tot_tok, 1), 5),
        "mae": round(tot_abs / max(tot_tok, 1), 5),
        "n_tokens": tot_tok,
    }


# =============================================================================
# Dual-Critic Evaluation (Before vs After Refit on IDENTICAL Frozen-Actor Rollouts)
# =============================================================================

@dataclass
class DualCalibRoot:
    opponent: str
    seed: int
    round: int
    tick: int
    snapshot: Any
    h_p0: torch.Tensor
    h_p1: torch.Tensor
    v_before: float
    v_after: float


@dataclass
class DualProbeRoot:
    opponent: str
    category: str
    seed: int
    round: int
    tick: int
    map_id: int
    forced_at: int
    forced_arg1: int
    forced_detail: str
    snapshot: Any
    h_p0: torch.Tensor
    hc_before: torch.Tensor
    hc_after: torch.Tensor
    h_p1: torch.Tensor
    v0_before: float
    v0_after: float


@torch.no_grad()
def _harvest_eval_roots_dual(
    opp_name: str,
    v5_before: V5DFAGruPolicy,
    v5_after: V5DFAGruPolicy,
    v4_opp: SpatialDFAGruPolicy,
    seeds: List[int],
    device: torch.device,
    amp_dtype: torch.dtype,
    v5_s2r: torch.Tensor,
    v4_s2r: torch.Tensor,
) -> Tuple[List[DualCalibRoot], List[DualProbeRoot], Dict[str, Any]]:
    """
    Runs 120 held-out games (seeds 101001..101120) with the frozen actor, tracking BOTH
    `hc_before` (original v5_3c critic) and `hc_after` (refit critic) in lockstep, harvesting:
      1. One R5-R9 natural calibration root per game (spread evenly across R5, R6, R7, R8, R9)
      2. Natural R6 forced-action probe roots (`PlaceFarm`, `UpgFarmP1_nat_*`, `LeadDef_*`)
    """
    B = len(seeds)
    env = btdb_env.VecOffsideEnv(
        DATA_DIR, B, FRAME_SKIP, MAX_TICKS, 0, 0.0, False, [MAP_PATH], 0, True, False, int(seeds[0])
    )
    env.set_disable_reserve(True)
    env.set_wait1_only(False)

    bm64 = _make_bit_masks_64(device)
    bm24 = _make_bit_masks_24(device)
    bm16 = _make_bit_masks_16(device)

    sp_tab = torch.from_numpy(env.map_spatial_table()).to(device, dtype=amp_dtype)
    v4_k_tab = v4_opp.encode_coarse_table(sp_tab).contiguous()
    cf_np, cxy_np = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
    oracle_keys = v5_after.encode_oracle_static_keys(torch.from_numpy(cf_np).to(device, dtype=amp_dtype))
    cand_xy_g = torch.from_numpy(cxy_np).to(device, dtype=torch.float32)

    o0_np = np.empty((B, V5_OBS_DIM), dtype=np.uint16)
    tm0_np = np.empty((B, V5_NUM_TYPES), dtype=np.bool_)
    pm0_np = np.empty((B, V5_NUM_PTR_TYPES), dtype=np.uint32)
    o1_np = np.empty((B, V5_OBS_DIM), dtype=np.uint16)
    tm1_np = np.empty((B, V5_NUM_TYPES), dtype=np.bool_)
    pm1_np = np.empty((B, V5_NUM_PTR_TYPES), dtype=np.uint32)
    c0_np = np.empty((B, 3, 2), dtype=np.uint64)
    c1_np = np.empty((B, 3, 2), dtype=np.uint64)
    v4_tm_np = np.empty((B, SPATIAL_NUM_TYPES), dtype=np.bool_)
    rew_np = np.empty((B,), dtype=np.float32)
    done_np = np.empty((B,), dtype=np.float32)
    rnd_np = np.ones((B,), dtype=np.int32)
    win_np = np.empty((B,), dtype=np.int32)
    aw0_np = np.ones((B,), dtype=np.uint8)
    aw1_np = np.ones((B,), dtype=np.uint8)
    mids_np = np.empty((B,), dtype=np.int64)

    env.reset_v5_into_bf16(
        o0_np, tm0_np, pm0_np, place_mode="oracle_ptr", cand_bits_p0=c0_np,
        obs_p1=o1_np, type_mask_p1=tm1_np, ptr_mask_p1=pm1_np, cand_bits_p1=c1_np, map_ids=mids_np,
    )
    torch.manual_seed(int(seeds[0]) + 17)

    h_p0 = v5_after.init_hidden(B, device, dtype=amp_dtype)
    hc_bef = v5_before.init_hidden(B, device, dtype=amp_dtype)
    hc_aft = v5_after.init_hidden(B, device, dtype=amp_dtype)
    h_p1 = v4_opp.init_hidden(B, device, dtype=amp_dtype)

    calib_target_r = np.array([5 + (i % 5) for i in range(B)], dtype=np.int32)  # R5..R9
    calib_done = np.zeros(B, dtype=bool)
    calib_roots: List[DualCalibRoot] = []

    probe_cats = (
        "PlaceFarm",
        "UpgFarmP1_nat_0to1",
        "UpgFarmP1_nat_1to2",
        "LeadDef_DartP1_Spult",
        "LeadDef_DartP1_Jugg",
        "LeadDef_PlaceAce",
        "LeadDef_AceP2_Pineapple",
        "LeadDef_DartP1_TowardSpult",
    )
    cap_probe = {c: np.zeros(B, dtype=bool) for c in probe_cats}
    probe_roots: List[DualProbeRoot] = []

    finished = np.zeros(B, dtype=bool)
    wins = draws = losses = 0
    term_rounds: List[int] = []

    max_steps = (MAX_TICKS // FRAME_SKIP) + 16
    for _step in range(max_steps):
        if finished.all():
            break

        o0_priv = torch.from_numpy(o0_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
        o1_priv = torch.from_numpy(o1_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
        mi_g = torch.from_numpy(mids_np).to(device, non_blocking=True)
        o0_act = apply_v5_sim2real(o0_priv, v5_s2r)
        o1_act = apply_v4_sim2real(v5_obs_to_v4_obs(o1_priv), v4_s2r)

        tm0_g = torch.from_numpy(tm0_np).to(device, non_blocking=True)
        pm0_g = torch.from_numpy(pm0_np.view(np.int32)).to(device, non_blocking=True)
        pb0_g = torch.from_numpy(c0_np.view(np.int64)).to(device, non_blocking=True)
        aw0_b = aw0_np > 0
        aw0_g = torch.from_numpy(aw0_b).to(device, non_blocking=True)

        h0_pre = h_p0
        hcb_pre = hc_bef
        hca_pre = hc_aft
        h1_pre = h_p1

        # Evaluate BOTH critics on current awake obs_priv!
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            rv_b, hcb_cand = v5_before.forward_critic_step(o0_priv, hc_bef, z=None)
            rv_a, hca_cand = v5_after.forward_critic_step(o0_priv, hc_aft, z=None)
        vb_all = v5_before.value_from_raw(rv_b).float().cpu().numpy()
        va_all = v5_after.value_from_raw(rv_a).float().cpu().numpy()
        aw3 = aw0_g.view(1, B, 1)
        hc_bef_next = torch.where(aw3, hcb_cand, hc_bef)
        hc_aft_next = torch.where(aw3, hca_cand, hc_aft)

        out5 = act_v5_batch(
            model=v5_after, env=env, player_idx=0, env_indices_np=None,
            obs_actor_gpu=o0_act, obs_priv_gpu=None, tmask_gpu=tm0_g, pmask_gpu=pm0_g,
            place_bits_gpu=pb0_g, map_ids_gpu=mi_g, awake_mask_gpu=aw0_g, awake_mask_cpu=aw0_b,
            h=h_p0, hc=None, bit_masks_64=bm64, bit_masks_24=bm24, bit_masks_16=bm16,
            oracle_static_keys=oracle_keys, oracle_cand_xy=cand_xy_g,
            greedy=False, compute_logp=False, amp_dtype=amp_dtype,
        )
        h0_next = out5["h"]

        # 1. Harvest R5-R9 calibration roots
        elig_cal = (~finished) & aw0_b & (~calib_done) & (rnd_np >= calib_target_r) & (rnd_np <= 9)
        if elig_cal.any():
            for i in np.flatnonzero(elig_cal).tolist():
                calib_done[i] = True
                summ = env.get_env_summary(i)
                calib_roots.append(
                    DualCalibRoot(
                        opponent=opp_name,
                        seed=int(seeds[i]),
                        round=int(summ["round"]),
                        tick=int(summ["tick"]),
                        snapshot=env.snapshot_env(i),
                        h_p0=h0_pre[0, i].detach().float().cpu().clone(),
                        h_p1=h1_pre[0, i].detach().float().cpu().clone(),
                        v_before=float(vb_all[i]),
                        v_after=float(va_all[i]),
                    )
                )

        # 2. Harvest R6 forced-action probe roots (R4-R10)
        elig_pr = (~finished) & aw0_b & (rnd_np >= 4) & (rnd_np <= 10)
        if elig_pr.any():
            o0_f32 = o0_priv.float().cpu().numpy()
            tw_all = o0_f32[:, OWN_TOWERS_START:OWN_TOWERS_END].reshape(B, NUM_TOWER_SLOTS, TOWER_FEAT_DIM)
            for i in np.flatnonzero(elig_pr).tolist():
                r_now = int(rnd_np[i])
                tw_i = tw_all[i]
                snap_cached = None

                def _get_snap():
                    nonlocal snap_cached
                    if snap_cached is None:
                        snap_cached = env.snapshot_env(i)
                    return snap_cached

                def _add_pr(cat: str, f_at: int, f_arg1: int, detail: str) -> None:
                    cap_probe[cat][i] = True
                    summ = env.get_env_summary(i)
                    probe_roots.append(
                        DualProbeRoot(
                            opponent=opp_name,
                            category=cat,
                            seed=int(seeds[i]),
                            round=int(summ["round"]),
                            tick=int(summ["tick"]),
                            map_id=int(mids_np[i]),
                            forced_at=int(f_at),
                            forced_arg1=int(f_arg1),
                            forced_detail=detail,
                            snapshot=_get_snap(),
                            h_p0=h0_pre[0, i].detach().float().cpu().clone(),
                            hc_before=hcb_pre[0, i].detach().float().cpu().clone(),
                            hc_after=hca_pre[0, i].detach().float().cpu().clone(),
                            h_p1=h1_pre[0, i].detach().float().cpu().clone(),
                            v0_before=float(vb_all[i]),
                            v0_after=float(va_all[i]),
                        )
                    )

                if (not cap_probe["PlaceFarm"][i]) and bool(tm0_np[i, 4]):
                    cand = _select_best_oracle_cand(
                        v5_after, h0_next[0, i : i + 1], o0_act[i : i + 1], 1, int(mids_np[i]),
                        c0_np[i, 1], oracle_keys, cand_xy_g, bm64, device, amp_dtype,
                    )
                    if cand is not None:
                        _add_pr("PlaceFarm", 4, cand, f"PlaceFarm(cand={cand})")

                if bool(tm0_np[i, 6]):
                    bits_u6 = int(pm0_np[i, 0])
                    if not cap_probe["UpgFarmP1_nat_0to1"][i]:
                        f0 = [
                            s for s in range(NUM_TOWER_SLOTS)
                            if ((bits_u6 >> s) & 1) and tw_i[s, 0] > 0.5 and tw_i[s, 2] > 0.5
                            and int(round(float(tw_i[s, 6]) * 4.0)) == 0
                            and int(round(float(tw_i[s, 7]) * 4.0)) == 0
                        ]
                        if f0:
                            sl = _select_best_ptr_slot(v5_after, h0_next[0, i : i + 1], o0_act[i : i + 1], 0, f0, device, amp_dtype)
                            _add_pr("UpgFarmP1_nat_0to1", 6, sl, f"UpgFarmP1(0-0->1-0,slot={sl})")
                    if not cap_probe["UpgFarmP1_nat_1to2"][i]:
                        f1 = [
                            s for s in range(NUM_TOWER_SLOTS)
                            if ((bits_u6 >> s) & 1) and tw_i[s, 0] > 0.5 and tw_i[s, 2] > 0.5
                            and int(round(float(tw_i[s, 6]) * 4.0)) == 1
                            and int(round(float(tw_i[s, 7]) * 4.0)) == 0
                        ]
                        if f1:
                            sl = _select_best_ptr_slot(v5_after, h0_next[0, i : i + 1], o0_act[i : i + 1], 0, f1, device, amp_dtype)
                            _add_pr("UpgFarmP1_nat_1to2", 6, sl, f"UpgFarmP1(1-0->2-0,slot={sl})")

                if r_now >= 8:
                    if bool(tm0_np[i, 6]):
                        bits_u6 = int(pm0_np[i, 0])
                        if not cap_probe["LeadDef_DartP1_Spult"][i]:
                            d2 = [
                                s for s in range(NUM_TOWER_SLOTS)
                                if ((bits_u6 >> s) & 1) and tw_i[s, 0] > 0.5 and tw_i[s, 1] > 0.5
                                and int(round(float(tw_i[s, 6]) * 4.0)) == 2
                            ]
                            if d2:
                                sl = _select_best_ptr_slot(v5_after, h0_next[0, i : i + 1], o0_act[i : i + 1], 0, d2, device, amp_dtype)
                                _add_pr("LeadDef_DartP1_Spult", 6, sl, f"UpgDartP1(2->3,slot={sl})")
                        if not cap_probe["LeadDef_DartP1_Jugg"][i]:
                            d3 = [
                                s for s in range(NUM_TOWER_SLOTS)
                                if ((bits_u6 >> s) & 1) and tw_i[s, 0] > 0.5 and tw_i[s, 1] > 0.5
                                and int(round(float(tw_i[s, 6]) * 4.0)) == 3
                            ]
                            if d3:
                                sl = _select_best_ptr_slot(v5_after, h0_next[0, i : i + 1], o0_act[i : i + 1], 0, d3, device, amp_dtype)
                                _add_pr("LeadDef_DartP1_Jugg", 6, sl, f"UpgDartP1(3->4,slot={sl})")
                        if not cap_probe["LeadDef_DartP1_TowardSpult"][i]:
                            d01 = [
                                s for s in range(NUM_TOWER_SLOTS)
                                if ((bits_u6 >> s) & 1) and tw_i[s, 0] > 0.5 and tw_i[s, 1] > 0.5
                                and int(round(float(tw_i[s, 6]) * 4.0)) in (0, 1)
                            ]
                            if d01:
                                sl = _select_best_ptr_slot(v5_after, h0_next[0, i : i + 1], o0_act[i : i + 1], 0, d01, device, amp_dtype)
                                _add_pr("LeadDef_DartP1_TowardSpult", 6, sl, f"UpgDartP1(0/1->+1,slot={sl})")
                    if (not cap_probe["LeadDef_PlaceAce"][i]) and bool(tm0_np[i, 5]):
                        cand = _select_best_oracle_cand(
                            v5_after, h0_next[0, i : i + 1], o0_act[i : i + 1], 2, int(mids_np[i]),
                            c0_np[i, 2], oracle_keys, cand_xy_g, bm64, device, amp_dtype,
                        )
                        if cand is not None:
                            _add_pr("LeadDef_PlaceAce", 5, cand, f"PlaceAce(cand={cand})")
                    if (not cap_probe["LeadDef_AceP2_Pineapple"][i]) and bool(tm0_np[i, 7]):
                        bits_u7 = int(pm0_np[i, 1])
                        a0 = [
                            s for s in range(NUM_TOWER_SLOTS)
                            if ((bits_u7 >> s) & 1) and tw_i[s, 0] > 0.5 and tw_i[s, 3] > 0.5
                            and int(round(float(tw_i[s, 7]) * 4.0)) == 0
                        ]
                        if a0:
                            sl = _select_best_ptr_slot(v5_after, h0_next[0, i : i + 1], o0_act[i : i + 1], 1, a0, device, amp_dtype)
                            _add_pr("LeadDef_AceP2_Pineapple", 7, sl, f"UpgAceP2(x-0->x-1,slot={sl})")

        env.get_spatial_type_masks_into(1, v4_tm_np)
        v4_tm_g = torch.from_numpy(v4_tm_np).to(device, non_blocking=True)
        at4, ac4, af4, _, _, _, _, _, h1_next, _, _ = act_spatial_batch(
            v4_opp, env, 1, None, o1_act, v4_tm_g, None, mi_g,
            v4_k_tab, h_p1, bm64, greedy=False, amp_dtype=amp_dtype,
        )
        h_p0, hc_bef, hc_aft, h_p1 = h0_next, hc_bef_next, hc_aft_next, h1_next

        env.step_mixed_v4_v5_into_bf16(
            True, False,
            out5["at_np"], out5["arg1_np"], out5["arg2_np"],
            at4, ac4, af4,
            o0_np, tm0_np, pm0_np, o1_np, tm1_np, pm1_np,
            rew_np, done_np, rnd_np, win_np, aw0_np, aw1_np,
            place_mode="oracle_ptr", cand_bits_p0=c0_np, cand_bits_p1=c1_np, map_ids=mids_np,
        )
        d_mask = done_np > 0.5
        if d_mask.any():
            just = d_mask & (~finished)
            for i in np.flatnonzero(just).tolist():
                finished[i] = True
                term_rounds.append(int(rnd_np[i]))
                wc = int(win_np[i])
                if wc > 0:
                    wins += 1
                elif wc < 0:
                    losses += 1
                else:
                    draws += 1
            dg = torch.from_numpy(d_mask).to(device)
            h_p0[:, dg, :] = 0.0
            hc_bef[:, dg, :] = 0.0
            hc_aft[:, dg, :] = 0.0
            h_p1[:, dg, :] = 0.0

    base_info = {
        "n_games": B,
        "wdl": f"{wins}-{draws}-{losses}",
        "wr_pct": round(100.0 * (wins + 0.5 * draws) / max(B, 1), 2),
        "avg_round": round(float(np.mean(term_rounds)) if term_rounds else 0.0, 2),
        "n_calib_roots": len(calib_roots),
        "n_probe_roots": len(probe_roots),
    }
    return calib_roots, probe_roots, base_info


@torch.no_grad()
def _eval_calib_roots_mc(
    roots: List[DualCalibRoot],
    v5_actor: V5DFAGruPolicy,
    v4_opp: SpatialDFAGruPolicy,
    R: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    v5_s2r: torch.Tensor,
    v4_s2r: torch.Tensor,
    base_seed: int,
    calib_fh: Any,
    chunk_roots: int = 60,
) -> Dict[str, Any]:
    """Estimates ground-truth continuation WR from each R5-R9 root via R rollouts and compares V_before vs V_after."""
    bm64 = _make_bit_masks_64(device)
    bm24 = _make_bit_masks_24(device)
    bm16 = _make_bit_masks_16(device)

    v_bef_list: List[float] = []
    v_aft_list: List[float] = []
    wr_list: List[float] = []
    tot_w = tot_d = tot_l = 0

    for ch_start in range(0, len(roots), chunk_roots):
        batch = roots[ch_start : ch_start + chunk_roots]
        B = len(batch)
        S = B * R
        env = btdb_env.VecOffsideEnv(
            DATA_DIR, S, FRAME_SKIP, MAX_TICKS, 0, 0.0, False, [MAP_PATH], 0, True, False, base_seed + ch_start * 19
        )
        env.set_disable_reserve(True)
        env.set_wait1_only(False)

        sp_tab = torch.from_numpy(env.map_spatial_table()).to(device, dtype=amp_dtype)
        v4_k_tab = v4_opp.encode_coarse_table(sp_tab).contiguous()
        cf_np, cxy_np = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
        oracle_keys = v5_actor.encode_oracle_static_keys(torch.from_numpy(cf_np).to(device, dtype=amp_dtype))
        cand_xy_g = torch.from_numpy(cxy_np).to(device, dtype=torch.float32)

        env.restore_groups_from_snapshots([rt.snapshot for rt in batch], R)

        o0_np = np.empty((S, V5_OBS_DIM), dtype=np.uint16)
        tm0_np = np.empty((S, V5_NUM_TYPES), dtype=np.bool_)
        pm0_np = np.empty((S, V5_NUM_PTR_TYPES), dtype=np.uint32)
        o1_np = np.empty((S, V5_OBS_DIM), dtype=np.uint16)
        tm1_np = np.empty((S, V5_NUM_TYPES), dtype=np.bool_)
        pm1_np = np.empty((S, V5_NUM_PTR_TYPES), dtype=np.uint32)
        c0_np = np.empty((S, 3, 2), dtype=np.uint64)
        c1_np = np.empty((S, 3, 2), dtype=np.uint64)
        v4_tm_np = np.empty((S, SPATIAL_NUM_TYPES), dtype=np.bool_)
        rew_np = np.empty((S,), dtype=np.float32)
        done_np = np.empty((S,), dtype=np.float32)
        rnd_np = np.empty((S,), dtype=np.int32)
        win_np = np.empty((S,), dtype=np.int32)
        aw0_np = np.ones((S,), dtype=np.uint8)
        aw1_np = np.ones((S,), dtype=np.uint8)
        mids_np = np.empty((S,), dtype=np.int64)

        env.extract_obs_v5_into_bf16(
            o0_np, tm0_np, pm0_np, place_mode="oracle_ptr", cand_bits_p0=c0_np,
            obs_p1=o1_np, type_mask_p1=tm1_np, ptr_mask_p1=pm1_np, cand_bits_p1=c1_np, map_ids=mids_np,
        )
        h0 = torch.stack([rt.h_p0 for rt in batch], dim=0).unsqueeze(0).to(device, dtype=amp_dtype).repeat_interleave(R, dim=1)
        h1 = torch.stack([rt.h_p1 for rt in batch], dim=0).unsqueeze(0).to(device, dtype=amp_dtype).repeat_interleave(R, dim=1)
        torch.manual_seed(base_seed + ch_start * 101 + 7)

        ep_done = np.zeros(S, dtype=bool)
        scores = np.full(S, 0.5, dtype=np.float64)
        wcodes = np.zeros(S, dtype=np.int32)

        max_steps = (MAX_TICKS // FRAME_SKIP) + 32
        for _step in range(max_steps):
            if ep_done.all():
                break
            o0_priv = torch.from_numpy(o0_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
            o1_priv = torch.from_numpy(o1_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
            mi_g = torch.from_numpy(mids_np).to(device, non_blocking=True)
            o0_act = apply_v5_sim2real(o0_priv, v5_s2r)
            o1_act = apply_v4_sim2real(v5_obs_to_v4_obs(o1_priv), v4_s2r)
            aw0_b = aw0_np > 0

            out5 = act_v5_batch(
                model=v5_actor, env=env, player_idx=0, env_indices_np=None,
                obs_actor_gpu=o0_act, obs_priv_gpu=None,
                tmask_gpu=torch.from_numpy(tm0_np).to(device, non_blocking=True),
                pmask_gpu=torch.from_numpy(pm0_np.view(np.int32)).to(device, non_blocking=True),
                place_bits_gpu=torch.from_numpy(c0_np.view(np.int64)).to(device, non_blocking=True),
                map_ids_gpu=mi_g, awake_mask_gpu=torch.from_numpy(aw0_b).to(device, non_blocking=True),
                awake_mask_cpu=aw0_b, h=h0, hc=None, bit_masks_64=bm64, bit_masks_24=bm24, bit_masks_16=bm16,
                oracle_static_keys=oracle_keys, oracle_cand_xy=cand_xy_g,
                greedy=False, compute_logp=False, amp_dtype=amp_dtype,
            )
            h0 = out5["h"]

            env.get_spatial_type_masks_into(1, v4_tm_np)
            v4_tm_g = torch.from_numpy(v4_tm_np).to(device, non_blocking=True)
            at4, ac4, af4, _, _, _, _, _, h1, _, _ = act_spatial_batch(
                v4_opp, env, 1, None, o1_act, v4_tm_g, None, mi_g,
                v4_k_tab, h1, bm64, greedy=False, amp_dtype=amp_dtype,
            )

            env.step_mixed_v4_v5_into_bf16(
                True, False,
                out5["at_np"], out5["arg1_np"], out5["arg2_np"],
                at4, ac4, af4,
                o0_np, tm0_np, pm0_np, o1_np, tm1_np, pm1_np,
                rew_np, done_np, rnd_np, win_np, aw0_np, aw1_np,
                place_mode="oracle_ptr", cand_bits_p0=c0_np, cand_bits_p1=c1_np, map_ids=mids_np,
            )
            d_mask = done_np > 0.5
            if d_mask.any():
                just = d_mask & (~ep_done)
                for idx_d in np.flatnonzero(just).tolist():
                    ep_done[idx_d] = True
                    wc = int(win_np[idx_d])
                    wcodes[idx_d] = wc
                    scores[idx_d] = 1.0 if wc > 0 else (0.0 if wc < 0 else 0.5)
                dg = torch.from_numpy(d_mask).to(device)
                h0[:, dg, :] = 0.0
                h1[:, dg, :] = 0.0

        sc_2d = scores.reshape(B, R)
        wc_2d = wcodes.reshape(B, R)
        for b_i, rt in enumerate(batch):
            wr_i = float(np.mean(sc_2d[b_i]))
            tot_w += int(np.sum(wc_2d[b_i] > 0))
            tot_d += int(np.sum(wc_2d[b_i] == 0))
            tot_l += int(np.sum(wc_2d[b_i] < 0))
            v_bef_list.append(rt.v_before)
            v_aft_list.append(rt.v_after)
            wr_list.append(wr_i)
            calib_fh.write(json.dumps({
                "opponent": rt.opponent, "seed": rt.seed, "round": rt.round, "tick": rt.tick,
                "R": R, "wr": round(wr_i, 4), "v_before": round(rt.v_before, 5), "v_after": round(rt.v_after, 5),
                "abs_err_before": round(abs(rt.v_before - wr_i), 5),
                "abs_err_after": round(abs(rt.v_after - wr_i), 5),
            }) + "\n")

    vb = np.asarray(v_bef_list, dtype=np.float64)
    va = np.asarray(v_aft_list, dtype=np.float64)
    wr = np.asarray(wr_list, dtype=np.float64)
    ae_b = np.abs(vb - wr)
    ae_a = np.abs(va - wr)
    mb, lob, hib = _bootstrap_mean_ci(ae_b, BOOT_RESAMPLES, base_seed + 11)
    ma, loa, hia = _bootstrap_mean_ci(ae_a, BOOT_RESAMPLES, base_seed + 13)
    wr_m, wr_lo, wr_hi = _bootstrap_mean_ci(wr, BOOT_RESAMPLES, base_seed + 17)

    eps = 1e-6
    bce_b = float(-np.mean(wr * np.log(np.clip(vb, eps, 1 - eps)) + (1 - wr) * np.log(np.clip(1 - vb, eps, 1 - eps))))
    bce_a = float(-np.mean(wr * np.log(np.clip(va, eps, 1 - eps)) + (1 - wr) * np.log(np.clip(1 - va, eps, 1 - eps))))

    return {
        "n_roots": len(roots),
        "n_rollouts": len(roots) * R,
        "wdl": f"{tot_w}-{tot_d}-{tot_l}",
        "true_wr": round(wr_m, 4),
        "true_wr_ci95": [round(wr_lo, 4), round(wr_hi, 4)],
        "before": {
            "mean_v": round(float(np.mean(vb)), 4),
            "mean_abs_err": round(mb, 4),
            "abs_err_ci95": [round(lob, 4), round(hib, 4)],
            "brier": round(float(np.mean((vb - wr) ** 2)), 4),
            "bce": round(bce_b, 4),
        },
        "after": {
            "mean_v": round(float(np.mean(va)), 4),
            "mean_abs_err": round(ma, 4),
            "abs_err_ci95": [round(loa, 4), round(hia, 4)],
            "brier": round(float(np.mean((va - wr) ** 2)), 4),
            "bce": round(bce_a, 4),
        },
        "_raw_abs_err_before": ae_b.tolist(),
        "_raw_abs_err_after": ae_a.tolist(),
        "_raw_v_before": vb.tolist(),
        "_raw_v_after": va.tolist(),
        "_raw_wr": wr.tolist(),
    }


@torch.no_grad()
def _eval_probe_roots_dual_alive_only(
    roots: List[DualProbeRoot],
    v5_before: V5DFAGruPolicy,
    v5_after: V5DFAGruPolicy,
    v4_opp: SpatialDFAGruPolicy,
    R: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    v5_s2r: torch.Tensor,
    v4_s2r: torch.Tensor,
    base_seed: int,
    probe_fh: Any,
    chunk_roots: int = 64,
) -> List[Dict[str, Any]]:
    """
    Runs paired CRN forced-action rollouts while tracking BOTH `critic_before` and `critic_after`
    in lockstep, recording STRICTLY ALIVE-ONLY dV_1 and dV_5 (never substituting term_score!).
    """
    if not roots:
        return []
    bm64 = _make_bit_masks_64(device)
    bm24 = _make_bit_masks_24(device)
    records: List[Dict[str, Any]] = []

    for ch_start in range(0, len(roots), chunk_roots):
        batch = roots[ch_start : ch_start + chunk_roots]
        B = len(batch)
        G = 2 * R
        S = B * G

        env = btdb_env.VecOffsideEnv(
            DATA_DIR, S, FRAME_SKIP, MAX_TICKS, 0, 0.0, False, [MAP_PATH], 0, True, False, base_seed + ch_start * 13
        )
        env.set_disable_reserve(True)
        env.set_wait1_only(False)

        sp_tab = torch.from_numpy(env.map_spatial_table()).to(device, dtype=amp_dtype)
        v4_k_tab = v4_opp.encode_coarse_table(sp_tab).contiguous()
        cf_np, cxy_np = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
        oracle_keys = v5_after.encode_oracle_static_keys(torch.from_numpy(cf_np).to(device, dtype=amp_dtype))
        cand_xy_g = torch.from_numpy(cxy_np).to(device, dtype=torch.float32)

        env.restore_groups_from_snapshots([rt.snapshot for rt in batch], G)

        o0_np = np.empty((S, V5_OBS_DIM), dtype=np.uint16)
        tm0_np = np.empty((S, V5_NUM_TYPES), dtype=np.bool_)
        pm0_np = np.empty((S, V5_NUM_PTR_TYPES), dtype=np.uint32)
        o1_np = np.empty((S, V5_OBS_DIM), dtype=np.uint16)
        tm1_np = np.empty((S, V5_NUM_TYPES), dtype=np.bool_)
        pm1_np = np.empty((S, V5_NUM_PTR_TYPES), dtype=np.uint32)
        c0_np = np.empty((S, 3, 2), dtype=np.uint64)
        c1_np = np.empty((S, 3, 2), dtype=np.uint64)
        v4_tm_np = np.empty((S, SPATIAL_NUM_TYPES), dtype=np.bool_)
        c_bits_scratch = np.empty((S, SPATIAL_WORDS), dtype=np.int64)
        rew_np = np.empty((S,), dtype=np.float32)
        done_np = np.empty((S,), dtype=np.float32)
        rnd_np = np.empty((S,), dtype=np.int32)
        win_np = np.empty((S,), dtype=np.int32)
        aw0_np = np.ones((S,), dtype=np.uint8)
        aw1_np = np.ones((S,), dtype=np.uint8)
        mids_np = np.empty((S,), dtype=np.int64)

        env.extract_obs_v5_into_bf16(
            o0_np, tm0_np, pm0_np, place_mode="oracle_ptr", cand_bits_p0=c0_np,
            obs_p1=o1_np, type_mask_p1=tm1_np, ptr_mask_p1=pm1_np, cand_bits_p1=c1_np, map_ids=mids_np,
        )

        h_p0 = torch.stack([rt.h_p0 for rt in batch], dim=0).unsqueeze(0).to(device, dtype=amp_dtype).repeat_interleave(G, dim=1)
        hc_bef = torch.stack([rt.hc_before for rt in batch], dim=0).unsqueeze(0).to(device, dtype=amp_dtype).repeat_interleave(G, dim=1)
        hc_aft = torch.stack([rt.hc_after for rt in batch], dim=0).unsqueeze(0).to(device, dtype=amp_dtype).repeat_interleave(G, dim=1)
        h_p1 = torch.stack([rt.h_p1 for rt in batch], dim=0).unsqueeze(0).to(device, dtype=amp_dtype).repeat_interleave(G, dim=1)

        arm_is_forced = torch.zeros((B, R, 2), dtype=torch.bool, device=device)
        arm_is_forced[:, :, 1] = True
        forced_mask_g = arm_is_forced.reshape(S)
        forced_at_g = torch.tensor([rt.forced_at for rt in batch], dtype=torch.int64, device=device).repeat_interleave(G)
        forced_a1_g = torch.tensor([rt.forced_arg1 for rt in batch], dtype=torch.int64, device=device).repeat_interleave(G)

        gen = torch.Generator(device=device)
        gen.manual_seed(base_seed + ch_start * 1009 + 77)

        ep_done = np.zeros(S, dtype=bool)
        term_score = np.full(S, 0.5, dtype=np.float64)

        # Alive-only critic snapshots at step 1 and step 5 (NaN if already done!)
        vb_alive: Dict[int, np.ndarray] = {}
        va_alive: Dict[int, np.ndarray] = {}
        alive_flag: Dict[int, np.ndarray] = {}

        max_steps = (MAX_TICKS // FRAME_SKIP) + 64
        for step in range(max_steps):
            o0_priv = torch.from_numpy(o0_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
            o1_priv = torch.from_numpy(o1_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
            mi_g = torch.from_numpy(mids_np).to(device, non_blocking=True)
            o0_act = apply_v5_sim2real(o0_priv, v5_s2r)
            o1_act = apply_v4_sim2real(v5_obs_to_v4_obs(o1_priv), v4_s2r)

            tm0_g = torch.from_numpy(tm0_np).to(device, non_blocking=True)
            pm0_g = torch.from_numpy(pm0_np.view(np.int32)).to(device, non_blocking=True)
            pb0_g = torch.from_numpy(c0_np.view(np.int64)).to(device, non_blocking=True)
            aw0_b = aw0_np > 0
            aw0_g = torch.from_numpy(aw0_b).to(device, non_blocking=True)

            # Evaluate original critic_before in lockstep (Semi-MDP GRU freezing)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                rv_b, hcb_cand = v5_before.forward_critic_step(o0_priv, hc_bef, z=None)
            vb_now = v5_before.value_from_raw(rv_b)
            hc_bef = torch.where(aw0_g.view(1, S, 1), hcb_cand, hc_bef)

            g0_t = _gumbel_noise((B, R, 1, V5_NUM_TYPES), device, gen).expand(B, R, 2, V5_NUM_TYPES).reshape(S, V5_NUM_TYPES)
            g0_p = _gumbel_noise((B, R, 1, NUM_TOWER_SLOTS), device, gen).expand(B, R, 2, NUM_TOWER_SLOTS).reshape(S, NUM_TOWER_SLOTS)
            g0_c = _gumbel_noise((B, R, 1, 128), device, gen).expand(B, R, 2, 128).reshape(S, 128)

            at0_np, a10_np, a20_np, h_p0, hc_aft, va_now = _act_v5_crn_step(
                model=v5_after, obs_actor_gpu=o0_act, obs_priv_gpu=o0_priv,
                tmask_gpu=tm0_g, pmask_gpu=pm0_g, cand_bits_gpu=pb0_g, map_ids_gpu=mi_g,
                awake_mask_gpu=aw0_g, h=h_p0, hc=hc_aft, oracle_keys=oracle_keys, cand_xy_g=cand_xy_g,
                bm64=bm64, bm24=bm24, g_type=g0_t, g_ptr=g0_p, g_cand=g0_c, amp_dtype=amp_dtype,
                forced_mask_gpu=forced_mask_g if step == 0 else None,
                forced_at_gpu=forced_at_g if step == 0 else None,
                forced_arg1_gpu=forced_a1_g if step == 0 else None,
            )

            if step in (1, 5):
                alive_now = ~ep_done
                alive_flag[step] = alive_now.copy()
                vb_alive[step] = np.where(alive_now, vb_now.float().cpu().numpy().astype(np.float64), np.nan)
                va_alive[step] = np.where(alive_now, va_now.float().cpu().numpy().astype(np.float64), np.nan)

            env.get_spatial_type_masks_into(1, v4_tm_np)
            v4_tm_g = torch.from_numpy(v4_tm_np).to(device, non_blocking=True)
            g1_t = _gumbel_noise((B, R, 1, SPATIAL_NUM_TYPES), device, gen).expand(B, R, 2, SPATIAL_NUM_TYPES).reshape(S, SPATIAL_NUM_TYPES)
            g1_c = _gumbel_noise((B, R, 1, 1200), device, gen).expand(B, R, 2, 1200).reshape(S, 1200)
            g1_f = _gumbel_noise((B, R, 1, 64), device, gen).expand(B, R, 2, 64).reshape(S, 64)

            at1_np, a11_np, a21_np, h_p1 = _act_v4_crn_step(
                v4_model=v4_opp, env=env, player_idx=1,
                obs_v4_act_gpu=o1_act, v4_tmask_gpu=v4_tm_g, map_ids_gpu=mi_g,
                k_table=v4_k_tab, h=h_p1, bm64=bm64,
                g_type=g1_t, g_coarse=g1_c, g_fine=g1_f,
                amp_dtype=amp_dtype, c_bits_scratch=c_bits_scratch,
            )

            env.step_mixed_v4_v5_into_bf16(
                True, False,
                at0_np, a10_np, a20_np, at1_np, a11_np, a21_np,
                o0_np, tm0_np, pm0_np, o1_np, tm1_np, pm1_np,
                rew_np, done_np, rnd_np, win_np, aw0_np, aw1_np,
                place_mode="oracle_ptr", cand_bits_p0=c0_np, cand_bits_p1=c1_np, map_ids=mids_np,
            )
            d_mask = done_np > 0.5
            if d_mask.any():
                just = d_mask & (~ep_done)
                for idx_d in np.flatnonzero(just).tolist():
                    ep_done[idx_d] = True
                    wc = int(win_np[idx_d])
                    term_score[idx_d] = 1.0 if wc > 0 else (0.0 if wc < 0 else 0.5)
                dg = torch.from_numpy(d_mask).to(device)
                h_p0[:, dg, :] = 0.0
                hc_bef[:, dg, :] = 0.0
                hc_aft[:, dg, :] = 0.0
                h_p1[:, dg, :] = 0.0
            if ep_done.all():
                break

        sc_3d = term_score.reshape(B, R, 2)
        for ck_s in (1, 5):
            if ck_s not in alive_flag:
                alive_flag[ck_s] = np.zeros(S, dtype=bool)
                vb_alive[ck_s] = np.full(S, np.nan, dtype=np.float64)
                va_alive[ck_s] = np.full(S, np.nan, dtype=np.float64)

        af1 = alive_flag[1].reshape(B, R, 2)
        af5 = alive_flag[5].reshape(B, R, 2)
        vb1 = vb_alive[1].reshape(B, R, 2)
        va1 = va_alive[1].reshape(B, R, 2)
        vb5 = vb_alive[5].reshape(B, R, 2)
        va5 = va_alive[5].reshape(B, R, 2)

        for b_i, rt in enumerate(batch):
            dwr = float(np.mean(sc_3d[b_i, :, 1] - sc_3d[b_i, :, 0]))
            both_alive_1 = af1[b_i, :, 0] & af1[b_i, :, 1]
            both_alive_5 = af5[b_i, :, 0] & af5[b_i, :, 1]
            dv1_b = float(np.mean(vb1[b_i, both_alive_1, 1] - vb1[b_i, both_alive_1, 0])) if both_alive_1.any() else None
            dv1_a = float(np.mean(va1[b_i, both_alive_1, 1] - va1[b_i, both_alive_1, 0])) if both_alive_1.any() else None
            dv5_b = float(np.mean(vb5[b_i, both_alive_5, 1] - vb5[b_i, both_alive_5, 0])) if both_alive_5.any() else None
            dv5_a = float(np.mean(va5[b_i, both_alive_5, 1] - va5[b_i, both_alive_5, 0])) if both_alive_5.any() else None
            rec = {
                "opponent": rt.opponent,
                "category": rt.category,
                "seed": rt.seed,
                "round": rt.round,
                "tick": rt.tick,
                "forced_detail": rt.forced_detail,
                "score_ctrl": round(float(np.mean(sc_3d[b_i, :, 0])), 4),
                "score_forced": round(float(np.mean(sc_3d[b_i, :, 1])), 4),
                "dWR": round(dwr, 5),
                "alive_pairs_1": int(both_alive_1.sum()),
                "alive_pairs_5": int(both_alive_5.sum()),
                "dV1_before": None if dv1_b is None else round(dv1_b, 6),
                "dV1_after": None if dv1_a is None else round(dv1_a, 6),
                "dV5_before": None if dv5_b is None else round(dv5_b, 6),
                "dV5_after": None if dv5_a is None else round(dv5_a, 6),
            }
            records.append(rec)
            probe_fh.write(json.dumps(rec) + "\n")

    return records


def _corr_summary(recs: List[Dict[str, Any]], key: str, boot_seed: int) -> Dict[str, Any]:
    pairs = [(r[key], r["dWR"]) for r in recs if r[key] is not None]
    n = len(pairs)
    if n < 3:
        return {"n": n, "r": None, "r_ci95": [None, None], "rho": None}
    xs = np.array([p[0] for p in pairs], dtype=np.float64)
    ys = np.array([p[1] for p in pairs], dtype=np.float64)
    r_val, rho_val = _pearson_and_spearman(xs, ys)
    # Bootstrap 95% CI on Pearson r
    rng = np.random.default_rng(boot_seed)
    boot_rs = []
    for _ in range(2000):
        idx = rng.integers(0, n, size=n)
        xb, yb = xs[idx], ys[idx]
        if np.std(xb) > 1e-12 and np.std(yb) > 1e-12:
            rv = float(np.corrcoef(xb, yb)[0, 1])
            if not math.isnan(rv):
                boot_rs.append(rv)
    if len(boot_rs) >= 20:
        lo, hi = np.percentile(boot_rs, [2.5, 97.5])
        ci = [round(float(lo), 4), round(float(hi), 4)]
    else:
        ci = [None, None]
    return {
        "n": n,
        "r": None if r_val is None else round(r_val, 4),
        "r_ci95": ci,
        "rho": None if rho_val is None else round(rho_val, 4),
    }


def _format_report_md(report: Dict[str, Any]) -> str:
    v = report["verdict"]
    lines = [
        "# R7 Diagnostic #3 — Frozen-Policy Monte-Carlo Critic Refit on `v5_3c`",
        "",
        f"- **Timestamp (UTC):** `{report['timestamp_utc']}` | **Git rev:** `{report['git_rev']}`",
        f"- **sim_hash:** `{report['sim_hash']}`",
        f"- **Actor Freeze Assertion:** `max(|actor_after - actor_before|) == {report['actor_max_abs_diff']:.1e}` (100% frozen)",
        f"- **Refit Training:** `{report['training']['total_episodes']:,}` complete MC episodes (`gamma=1.0, gae_lambda=1.0`, BCE) across 6-opp pool (`{report['training']['total_grad_steps']}` critic-only optimizer steps)",
        f"- **Verdict:** **`{v['verdict_code']}`**",
        f"  - {v['rationale']}",
        "",
        "## 1. Held-Out R5–R9 Calibration (`mean |V - WR|`, Target `<= 0.15`)",
        "",
        "- Seeds `101001..101120` (strictly held-out from refit), `R=8` continuation rollouts per root.",
        "",
        "| Opponent | Split | Roots | True WR | Before `|V-WR|` [95% CI] | Before `mean V` | After `|V-WR|` [95% CI] | After `mean V` | Before -> After BCE |",
        "| :--- | :---: | ---: | ---: | :---: | ---: | :---: | ---: | :---: |",
    ]
    for spec in EVAL_OPPONENT_SPECS:
        nm = spec["name"]
        c = report["eval_calibration"]["per_opponent"][nm]
        split = "HELD-OUT EXP" if spec["held_out_opp"] else "held-out seeds"
        b, a = c["before"], c["after"]
        lines.append(
            f"| `{nm}` | {split} | {c['n_roots']} | {100*c['true_wr']:.1f}% | "
            f"{b['mean_abs_err']:.3f} [{b['abs_err_ci95'][0]:.3f}, {b['abs_err_ci95'][1]:.3f}] | {b['mean_v']:.3f} | "
            f"**{a['mean_abs_err']:.3f}** [{a['abs_err_ci95'][0]:.3f}, {a['abs_err_ci95'][1]:.3f}] | {a['mean_v']:.3f} | "
            f"{b['bce']:.3f} -> **{a['bce']:.3f}** |"
        )
    for grp_k, grp_lbl in (
        ("pooled_all_5", "**POOLED (all 5 opps)**"),
        ("pooled_heldout_2", "**POOLED (2 strictly held-out exploiters)**"),
        ("pooled_r6_3", "**POOLED (3 R6 probe opps)**"),
    ):
        g = report["eval_calibration"][grp_k]
        b, a = g["before"], g["after"]
        lines.append(
            f"| {grp_lbl} | — | {g['n_roots']} | {100*g['true_wr']:.1f}% | "
            f"{b['mean_abs_err']:.3f} [{b['abs_err_ci95'][0]:.3f}, {b['abs_err_ci95'][1]:.3f}] | {b['mean_v']:.3f} | "
            f"**{a['mean_abs_err']:.3f}** [{a['abs_err_ci95'][0]:.3f}, {a['abs_err_ci95'][1]:.3f}] | {a['mean_v']:.3f} | "
            f"{b['bce']:.3f} -> **{a['bce']:.3f}** |"
        )

    lines += [
        "",
        "## 2. Held-Out Forced-Action Alive-Only `r(dV, dWR)` (Target `>= 0.30`)",
        "",
        "- Strictly **alive-only** pairs (BOTH Control and Forced arms alive at step `k`; `term_score` NEVER substituted).",
        "",
        "| Subset | N (alive@5) | Before `r(dV1, dWR)` | After `r(dV1, dWR)` [95% CI] | Before `r(dV5, dWR)` | After `r(dV5, dWR)` [95% CI] | After `rho(dV5)` |",
        "| :--- | ---: | :---: | :---: | :---: | :---: | ---: |",
    ]
    def _fmt_r(d: Dict[str, Any], with_ci: bool = False) -> str:
        if d["r"] is None:
            return "—"
        if with_ci and d["r_ci95"][0] is not None:
            return f"**{d['r']:+.3f}** [{d['r_ci95'][0]:+.3f}, {d['r_ci95'][1]:+.3f}]"
        return f"{d['r']:+.3f}"

    for key_lbl, blk in report["eval_probe_corr"]["summary_rows"]:
        rho_v = blk["dV5_after"]["rho"]
        rho_s = "—" if rho_v is None else f"{rho_v:+.3f}"
        lines.append(
            f"| {key_lbl} | {blk['dV5_after']['n']} | {_fmt_r(blk['dV1_before'])} | {_fmt_r(blk['dV1_after'], True)} | "
            f"{_fmt_r(blk['dV5_before'])} | {_fmt_r(blk['dV5_after'], True)} | {rho_s} |"
        )

    lines += [
        "",
        "## 3. Critic Refit Training Curve (Held-Out Exploiter Validation BCE)",
        "",
        "| Batch | Cum Episodes | Grad Steps | Train BCE | Held-Out Exp BCE | Held-Out Exp MAE |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for pt in report["training"]["curve"]:
        lines.append(
            f"| {pt['batch']} | {pt['cum_episodes']:,} | {pt['grad_steps']} | {pt['train_bce']:.4f} | "
            f"**{pt['val_ho_bce']:.4f}** | {pt['val_ho_mae']:.4f} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="R7 Diagnostic #3: Frozen-Policy Critic Refit on v5_3c")
    ap.add_argument("--batches", type=int, default=96, help="Total rollout batches across 6-opp pool (16 rounds x 6 opps = 96 batches x 128 eps = 12,288 eps)")
    ap.add_argument("--batch-envs", type=int, default=128)
    ap.add_argument("--epochs-per-batch", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--lr-end", type=float, default=5e-5)
    ap.add_argument("--calib-R", type=int, default=8)
    ap.add_argument("--probe-R", type=int, default=4)
    args = ap.parse_args()

    t0 = time.perf_counter()
    env_info = _verify_env_v2026_5()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    _log(f"START | sim_hash={env_info['sim_hash']} | device={device}")

    torch.manual_seed(12301)
    np.random.seed(12301)

    v5_model, ckpt_v5 = load_v5_model(
        str(V5_3C_CKPT), device, expected_sim_hash=EXPECTED_SIM_HASH, allow_hash_mismatch=True
    )
    assert bool(ckpt_v5.get("sim2real", False)), "v5_3c checkpoint must have sim2real=True!"

    # Keep pristine frozen copy of BEFORE model (for exact paired before-vs-after eval) AND actor snapshot for strict assertion!
    v5_before = copy.deepcopy(v5_model).to(device=device, dtype=amp_dtype).eval()
    if device.type == "cuda":
        v5_before.gru.flatten_parameters()
        v5_before.critic_gru.flatten_parameters()
    for p in v5_before.parameters():
        p.requires_grad_(False)

    actor_before_sd = {
        n: p.detach().float().cpu().clone()
        for n, p in v5_model.named_parameters()
        if not _is_critic_param(n)
    }
    # Freeze 100% of actor parameters!
    n_actor_p = 0
    n_critic_p = 0
    for n, p in v5_model.named_parameters():
        if _is_critic_param(n):
            p.requires_grad_(True)
            n_critic_p += p.numel()
        else:
            p.requires_grad_(False)
            n_actor_p += p.numel()
    _log(f"Frozen actor params={n_actor_p:,} | Trainable critic params={n_critic_p:,}")

    crit_groups, crit_params = _make_adamw_groups(v5_model, select_critic=True, lr=args.lr, weight_decay=1e-4)
    opt_critic = torch.optim.AdamW(crit_groups, eps=1e-5)

    v5_s2r = build_v5_sim2real_mask(V5_OBS_DIM, device, amp_dtype)
    v4_s2r = build_v4_sim2real_mask(V4_OBS_DIM, device, amp_dtype)
    bm64 = _make_bit_masks_64(device)
    bm24 = _make_bit_masks_24(device)
    bm16 = _make_bit_masks_16(device)

    # Load all training pool opponents + held-out validation opponents
    train_opps: List[Tuple[Dict[str, Any], Any]] = []
    for sp in TRAIN_POOL_SPECS:
        if sp["kind"] == "v4":
            m, _ = load_spatial_model(
                str(sp["path"]), device, expected_sim_hash=EXPECTED_SIM_HASH, allow_hash_mismatch=True, for_training=False
            )
            m = m.to(device=device, dtype=amp_dtype).eval()
            if device.type == "cuda":
                m.gru.flatten_parameters()
            train_opps.append((sp, m))
        elif sp["kind"] == "v5":
            m, _ = load_v5_model(
                str(sp["path"]), device, expected_sim_hash=EXPECTED_SIM_HASH, allow_hash_mismatch=True
            )
            m = m.to(device=device, dtype=amp_dtype).eval()
            if device.type == "cuda":
                m.gru.flatten_parameters()
            train_opps.append((sp, m))
        else:
            train_opps.append((sp, v5_before))

    eval_v4_models: Dict[str, SpatialDFAGruPolicy] = {}
    for sp in EVAL_OPPONENT_SPECS:
        m, _ = load_spatial_model(
            str(sp["path"]),
            device,
            expected_sim_hash=EXPECTED_SIM_HASH,
            allow_hash_mismatch=(sp["hash"] != EXPECTED_SIM_HASH),
            for_training=False,
        )
        m = m.to(device=device, dtype=amp_dtype).eval()
        if device.type == "cuda":
            m.gru.flatten_parameters()
        eval_v4_models[sp["name"]] = m

    # Pre-collect a fixed strictly held-out exploiter validation set (NEVER trained on!) to monitor BCE plateau
    val_ho_trajs: List[EpisodeCritTraj] = []
    for vi, ho_nm in enumerate(("c3_post_e2_cross_t256", "exp_e2_cross_vs_s2_stage2")):
        val_ho_trajs.extend(
            _collect_mc_episodes_vs_v4(
                ho_nm, v5_before, eval_v4_models[ho_nm], 64, 199001 + vi * 500,
                device, amp_dtype, v5_s2r, v4_s2r, bm64, bm24, bm16,
            )
        )
    val_init = _eval_critic_bce_on_trajs(v5_model, val_ho_trajs, device)
    _log(f"[VAL-INIT] Held-out exploiters (128 eps): BCE={val_init['bce']:.4f}, MAE={val_init['mae']:.4f}, Brier={val_init['brier']:.4f}")

    # Rolling replay buffer of recent episodes across all 6 opponents so every gradient step sees balanced wide pool!
    ring_by_opp: Dict[str, collections.deque] = {sp["name"]: collections.deque(maxlen=256) for sp in TRAIN_POOL_SPECS}
    opp_ep_counts: Dict[str, int] = {sp["name"]: 0 for sp in TRAIN_POOL_SPECS}
    opp_wins: Dict[str, float] = {sp["name"]: 0.0 for sp in TRAIN_POOL_SPECS}

    curve: List[Dict[str, Any]] = [
        {"batch": 0, "cum_episodes": 0, "grad_steps": 0, "train_bce": val_init["bce"], "val_ho_bce": val_init["bce"], "val_ho_mae": val_init["mae"]}
    ]
    total_episodes = 0
    grad_steps = 0
    n_pool = len(train_opps)

    for b_idx in range(1, args.batches + 1):
        sp, opp_m = train_opps[(b_idx - 1) % n_pool]
        onm = sp["name"]
        b_seed = TRAIN_SEED_BASE + b_idx * 257
        if sp["kind"] == "v4":
            new_trajs = _collect_mc_episodes_vs_v4(
                onm, v5_before, opp_m, args.batch_envs, b_seed,
                device, amp_dtype, v5_s2r, v4_s2r, bm64, bm24, bm16,
            )
        else:
            new_trajs = _collect_mc_episodes_vs_v5(
                onm, v5_before, opp_m, args.batch_envs, b_seed,
                device, amp_dtype, v5_s2r, bm64, bm24, bm16, dual_p1=(sp["kind"] == "v5_self"),
            )
        for tr in new_trajs:
            ring_by_opp[onm].append(tr)
            opp_ep_counts[onm] += 1
            opp_wins[onm] += tr.outcome
        total_episodes += len(new_trajs)

        # Wait until all 6 opponents have at least 1 batch in the buffer before updating!
        if b_idx < n_pool:
            continue

        # Cosine LR schedule
        prog = min(1.0, (b_idx - n_pool) / max(args.batches - n_pool, 1))
        cur_lr = args.lr_end + 0.5 * (args.lr - args.lr_end) * (1.0 + math.cos(math.pi * prog))
        for pg in opt_critic.param_groups:
            pg["lr"] = cur_lr

        # Balanced minibatch sampling across all 6 opponents from ring buffer
        v5_model.train()
        batch_bces: List[float] = []
        for _ep in range(args.epochs_per_batch):
            sampled: List[EpisodeCritTraj] = []
            for sp2, _ in train_opps:
                dq = ring_by_opp[sp2["name"]]
                k_take = min(len(dq), 32)
                idxs = np.random.choice(len(dq), size=k_take, replace=False)
                for ii in idxs.tolist():
                    sampled.append(dq[ii])
            np.random.shuffle(sampled)
            for mb_s in range(0, len(sampled), 64):
                mb = sampled[mb_s : mb_s + 64]
                obs_p, bs_cpu, tgt_p, B_mb = _pack_episodes_for_critic(mb, device)
                hc0 = torch.zeros((1, B_mb, v5_model.gru_dim), dtype=torch.float32, device=device)
                raw_v = v5_model.forward_critic_packed(obs_p, bs_cpu, hc0, use_bf16=(device.type == "cuda")).float()
                loss = F.binary_cross_entropy_with_logits(raw_v, tgt_p)
                opt_critic.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(crit_params, 1.0)
                opt_critic.step()
                grad_steps += 1
                batch_bces.append(float(loss.item()))

        if (b_idx % 12 == 0) or (b_idx == args.batches):
            val_m = _eval_critic_bce_on_trajs(v5_model, val_ho_trajs, device)
            tr_bce = float(np.mean(batch_bces)) if batch_bces else 0.0
            curve.append({
                "batch": b_idx,
                "cum_episodes": total_episodes,
                "grad_steps": grad_steps,
                "train_bce": round(tr_bce, 5),
                "val_ho_bce": val_m["bce"],
                "val_ho_mae": val_m["mae"],
            })
            _log(
                f"[REFIT b={b_idx:3d}/{args.batches}] eps={total_episodes:6d} steps={grad_steps:4d} lr={cur_lr:.1e} | "
                f"train_BCE={tr_bce:.4f} | val_HO_BCE={val_m['bce']:.4f} val_HO_MAE={val_m['mae']:.4f}"
            )

    # STRICT ASSERTION: 100% of actor parameters unchanged bit-identically!
    max_actor_diff = 0.0
    for n, p in v5_model.named_parameters():
        if not _is_critic_param(n):
            diff = float((p.detach().float().cpu() - actor_before_sd[n]).abs().max().item())
            max_actor_diff = max(max_actor_diff, diff)
    assert max_actor_diff == 0.0, f"FATAL: actor parameters drifted during frozen critic refit ({max_actor_diff})!"
    _log(f"[ASSERT] Actor freeze verified EXACT: max(|actor_after - actor_before|) == {max_actor_diff:.1e}")

    # Save refit checkpoint cleanly
    CKPT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_save = copy.deepcopy(ckpt_v5)
    ckpt_save["model"] = {k: v.detach().cpu() for k, v in v5_model.state_dict().items()}
    ckpt_save["r7_critic_refit_episodes"] = total_episodes
    ckpt_save["r7_critic_refit_steps"] = grad_steps
    torch.save(ckpt_save, str(CKPT_OUT_DIR / "latest.pt"))

    # Prepare bf16 eval copy of v5_after
    v5_after = copy.deepcopy(v5_model).to(device=device, dtype=amp_dtype).eval()
    if device.type == "cuda":
        v5_after.gru.flatten_parameters()
        v5_after.critic_gru.flatten_parameters()

    # Release ring buffer memory before evaluation
    ring_by_opp.clear()
    val_ho_trajs.clear()

    # =========================================================================
    # Evaluation A & B on Strictly Held-Out Probe Seeds (101001..101120)
    # =========================================================================
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    calib_per_opp: Dict[str, Any] = {}
    harvest_infos: Dict[str, Any] = {}
    all_probe_recs: List[Dict[str, Any]] = []

    with open(LOG_DIR / "critic_refit_calib_roots.jsonl", "w", encoding="utf-8") as cfh, \
         open(LOG_DIR / "critic_refit_probe_roots.jsonl", "w", encoding="utf-8") as pfh:
        for idx, sp in enumerate(EVAL_OPPONENT_SPECS):
            onm = sp["name"]
            v4_m = eval_v4_models[onm]
            cal_roots, pr_roots, hinfo = _harvest_eval_roots_dual(
                onm, v5_before, v5_after, v4_m, PROBE_SEEDS, device, amp_dtype, v5_s2r, v4_s2r
            )
            harvest_infos[onm] = hinfo
            _log(
                f"[EVAL-HARVEST] {onm:26s}: {hinfo['wdl']} ({hinfo['wr_pct']:.1f}%, AvgR={hinfo['avg_round']:.1f}) | "
                f"calib_roots={hinfo['n_calib_roots']} probe_roots={hinfo['n_probe_roots']}"
            )
            cal_res = _eval_calib_roots_mc(
                cal_roots, v5_after, v4_m, args.calib_R, device, amp_dtype, v5_s2r, v4_s2r,
                base_seed=20267400 + idx * 1000, calib_fh=cfh,
            )
            calib_per_opp[onm] = cal_res
            _log(
                f"[CALIB] {onm:26s}: trueWR={100*cal_res['true_wr']:5.1f}% | "
                f"|V-WR|: {cal_res['before']['mean_abs_err']:.3f} -> {cal_res['after']['mean_abs_err']:.3f} | "
                f"BCE: {cal_res['before']['bce']:.3f} -> {cal_res['after']['bce']:.3f}"
            )
            pr_recs = _eval_probe_roots_dual_alive_only(
                pr_roots, v5_before, v5_after, v4_m, args.probe_R, device, amp_dtype, v5_s2r, v4_s2r,
                base_seed=20267800 + idx * 1000, probe_fh=pfh,
            )
            all_probe_recs.extend(pr_recs)

    def _pool_calib(opp_names: Sequence[str], bseed: int) -> Dict[str, Any]:
        vb = np.concatenate([np.array(calib_per_opp[o]["_raw_v_before"]) for o in opp_names])
        va = np.concatenate([np.array(calib_per_opp[o]["_raw_v_after"]) for o in opp_names])
        wr = np.concatenate([np.array(calib_per_opp[o]["_raw_wr"]) for o in opp_names])
        aeb = np.abs(vb - wr)
        aea = np.abs(va - wr)
        mb, lob, hib = _bootstrap_mean_ci(aeb, BOOT_RESAMPLES, bseed)
        ma, loa, hia = _bootstrap_mean_ci(aea, BOOT_RESAMPLES, bseed + 7)
        eps = 1e-6
        bce_b = float(-np.mean(wr * np.log(np.clip(vb, eps, 1 - eps)) + (1 - wr) * np.log(np.clip(1 - vb, eps, 1 - eps))))
        bce_a = float(-np.mean(wr * np.log(np.clip(va, eps, 1 - eps)) + (1 - wr) * np.log(np.clip(1 - va, eps, 1 - eps))))
        return {
            "n_roots": int(wr.size),
            "true_wr": round(float(np.mean(wr)), 4),
            "before": {"mean_v": round(float(np.mean(vb)), 4), "mean_abs_err": round(mb, 4), "abs_err_ci95": [round(lob, 4), round(hib, 4)], "brier": round(float(np.mean((vb - wr) ** 2)), 4), "bce": round(bce_b, 4)},
            "after": {"mean_v": round(float(np.mean(va)), 4), "mean_abs_err": round(ma, 4), "abs_err_ci95": [round(loa, 4), round(hia, 4)], "brier": round(float(np.mean((va - wr) ** 2)), 4), "bce": round(bce_a, 4)},
        }

    pooled_all_5 = _pool_calib([s["name"] for s in EVAL_OPPONENT_SPECS], 20268101)
    pooled_ho_2 = _pool_calib([s["name"] for s in EVAL_OPPONENT_SPECS if s["held_out_opp"]], 20268102)
    pooled_r6_3 = _pool_calib([s["name"] for s in EVAL_OPPONENT_SPECS if s["r6_opp"]], 20268103)

    # Strip private raw arrays before JSON serialization
    calib_clean = {}
    for o, d in calib_per_opp.items():
        calib_clean[o] = {k: val for k, val in d.items() if not k.startswith("_raw_")}

    # Correlation summaries (strictly alive-only!)
    def _blk(recs_sub: List[Dict[str, Any]], bs: int) -> Dict[str, Any]:
        return {
            "dV1_before": _corr_summary(recs_sub, "dV1_before", bs + 1),
            "dV1_after": _corr_summary(recs_sub, "dV1_after", bs + 2),
            "dV5_before": _corr_summary(recs_sub, "dV5_before", bs + 3),
            "dV5_after": _corr_summary(recs_sub, "dV5_after", bs + 4),
        }

    r6_names = {s["name"] for s in EVAL_OPPONENT_SPECS if s["r6_opp"]}
    ho_names = {s["name"] for s in EVAL_OPPONENT_SPECS if s["held_out_opp"]}

    summary_rows: List[Tuple[str, Dict[str, Any]]] = [
        ("**ALL 5 Opponents (pooled)**", _blk(all_probe_recs, 20269000)),
        ("**R6 3 Opponents (pooled)**", _blk([r for r in all_probe_recs if r["opponent"] in r6_names], 20269010)),
        ("**2 Strictly Held-Out Exploiters**", _blk([r for r in all_probe_recs if r["opponent"] in ho_names], 20269020)),
    ]
    for idx, sp in enumerate(EVAL_OPPONENT_SPECS):
        onm = sp["name"]
        summary_rows.append((f"`{onm}`", _blk([r for r in all_probe_recs if r["opponent"] == onm], 20269100 + idx * 10)))
    for cidx, cat in enumerate(("PlaceFarm", "LeadDef_DartP1_Spult", "LeadDef_DartP1_Jugg", "LeadDef_PlaceAce")):
        sub = [r for r in all_probe_recs if r["category"] == cat]
        if len(sub) >= 3:
            summary_rows.append((f"Category `{cat}`", _blk(sub, 20269200 + cidx * 10)))

    # Decision rule verdict
    cal_all = pooled_all_5["after"]["mean_abs_err"]
    cal_ho = pooled_ho_2["after"]["mean_abs_err"]
    r5_all = summary_rows[0][1]["dV5_after"]["r"]
    r1_all = summary_rows[0][1]["dV1_after"]["r"]
    r5_r6 = summary_rows[1][1]["dV5_after"]["r"]
    best_r = max(x for x in (r5_all, r1_all, r5_r6) if x is not None) if any(x is not None for x in (r5_all, r1_all, r5_r6)) else -1.0

    calib_pass = (cal_all <= 0.15) and (cal_ho <= 0.15)
    corr_pass = (best_r >= 0.30)
    if calib_pass and corr_pass:
        v_code = "PASS"
        rationale = (
            f"Refit critic passed BOTH gates: held-out R5-R9 mean |V-WR| dropped from {pooled_all_5['before']['mean_abs_err']:.3f} -> "
            f"{cal_all:.3f} (pooled all 5) and {pooled_ho_2['before']['mean_abs_err']:.3f} -> {cal_ho:.3f} (2 strictly held-out exploiters, <= 0.15), "
            f"AND alive-only r(dV, dWR) reached {best_r:+.3f} (>= 0.30; r(dV5)={r5_all}, r(dV1)={r1_all}). "
            f"Privileged critic CAN see the threat once calibrated on a wide pool; safe to A/B lambda/T or revisit fixed search."
        )
    elif calib_pass and (not corr_pass):
        v_code = "FAIL_PARTIAL_CALIB_OK_BUT_LOW_DV_CORR"
        rationale = (
            f"Calibration PASSED (|V-WR|={cal_all:.3f} all-5, {cal_ho:.3f} held-out exploiters <= 0.15), "
            f"but alive-only r(dV, dWR) remained < 0.30 (best={best_r:+.3f}; r(dV5)={r5_all}, r(dV1)={r1_all}). "
            f"Global win-rate calibration succeeds, yet per-action counterfactual sensitivity is still too weak for search."
        )
    else:
        v_code = "FAIL"
        rationale = (
            f"Refit critic FAILED gates: held-out R5-R9 |V-WR|={cal_all:.3f} (all-5) / {cal_ho:.3f} (2 held-out exploiters) [target <= 0.15]; "
            f"alive-only r(dV5, dWR)={r5_all}, r(dV1, dWR)={r1_all} [target >= 0.30]. "
            f"Even with frozen-policy MC refit, critic cannot generalize threat detection to held-out exploiters -> inspect opponent-history / observation features first."
        )

    report = {
        "diagnostic": "diag3_critic_refit",
        "timestamp_utc": _utc_now(),
        "git_rev": git_short_rev(),
        "sim_hash": env_info["sim_hash"],
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "v5_ckpt": str(V5_3C_CKPT),
        "v5_ckpt_sha256": sha256_file(V5_3C_CKPT),
        "refit_ckpt": str(CKPT_OUT_DIR / "latest.pt"),
        "actor_max_abs_diff": max_actor_diff,
        "training": {
            "total_episodes": total_episodes,
            "total_grad_steps": grad_steps,
            "opp_episodes": opp_ep_counts,
            "opp_wr_pct": {k: round(100.0 * opp_wins[k] / max(opp_ep_counts[k], 1), 2) for k in opp_ep_counts},
            "curve": curve,
        },
        "eval_harvest": harvest_infos,
        "eval_calibration": {
            "per_opponent": calib_clean,
            "pooled_all_5": pooled_all_5,
            "pooled_heldout_2": pooled_ho_2,
            "pooled_r6_3": pooled_r6_3,
        },
        "eval_probe_corr": {
            "n_total_probe_roots": len(all_probe_recs),
            "summary_rows": summary_rows,
        },
        "verdict": {
            "verdict_code": v_code,
            "calib_pass": calib_pass,
            "corr_pass": corr_pass,
            "pooled_all5_abs_err_after": cal_all,
            "pooled_ho2_abs_err_after": cal_ho,
            "alive_r_dV5_all": r5_all,
            "alive_r_dV1_all": r1_all,
            "rationale": rationale,
        },
    }

    out_json = LOG_DIR / "critic_refit_report.json"
    out_md = LOG_DIR / "critic_refit_report.md"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md = _format_report_md(report)
    out_md.write_text(md, encoding="utf-8")
    _log(f"COMPLETE in {(time.perf_counter()-t0)/60.0:.2f} min | VERDICT: {v_code}")
    print("\n" + md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
