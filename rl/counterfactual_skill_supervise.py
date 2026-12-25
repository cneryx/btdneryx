"""
Step 2B — 5-Skill Counterfactual Rollout Supervision (`rl/counterfactual_skill_supervise.py`).

Improves `checkpoints_step2_skills/v4_skill_bc.pt` -> `checkpoints_step2_skills/v4_skill_cf.pt`
directly from actual simulation outcomes via Common-Random-Number (CRN) paired counterfactual
rollouts across ALL 5 skills from `docs/research_audit_r4_strategy.md`:
  1. Placement Skill : R1-R12 Dart/Jugg/Ace roots, K=16 legal coarse spots x R=4 CRN, H=60 (~2 rounds)
  2. Farming Skill   : R2-R15 macro roots (cash >= $400, Farm/Upg legal), K=6 economic choices x R=4 CRN, H=110 (~3 rounds)
  3. Defense Skill   : R10-R18 rush-threat roots vs v4_macro_v1 / exploiter_vs_macro_v1, K=8 defensive choices x R=4 CRN, H=60 (~2 rounds)
  4. Micro Skill     : R17-R28 high-threat MOAB/BFB/ZOMG/Ceramic roots, K=6 micro choices x R=4 CRN, H=45 (~1.5 rounds)
  5. Late-Game Skill : R20-R30 symmetric roots (strictly disjoint training prefix of offside_dfa_brf_r14_35_v4.btdbarch),
                       K=8 defend/counter-rush/farm choices x R=4 CRN, H=60 (~2 rounds)

Then runs supervised policy + privileged critic distillation:
  `KL(pi_cf || pi_theta) + 0.5 * CE_coarse_cf + BCE(V_theta, V_cf)`
blended 50/50 with live on-policy stateful DAgger anti-forgetting batches -> `v4_skill_cf.pt`.
"""

from __future__ import annotations

import argparse
import collections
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
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import btdb_env
from rl.distill_dfa_skills_v4 import (
    CriticEpisodeBuffer,
    OpponentPool,
    _TeeLogger,
    _cosine_lr,
)
from rl.train_spatial import (
    OBS_GLOBAL_DIM,
    SPATIAL_CELLS,
    SPATIAL_FINE_CELLS,
    SPATIAL_NUM_TYPES,
    SPATIAL_W,
    SPATIAL_H,
    SPATIAL_WORDS,
    V4_OBS_DIM,
    SpatialDFAGruPolicy,
    _is_critic_param,
    _make_adamw_param_groups,
    _make_bit_masks_64,
    _make_v4_swap_cols,
    _sync_bf16_copy,
    act_spatial_batch,
    apply_sim2real_obs_mask,
    build_sim2real_obs_mask,
    load_spatial_model,
    save_spatial_checkpoint,
    unpack_u64_bits_64,
    unpack_u64_bits_1200,
)
from rl.train_v5 import V5_ORACLE_K_DEFAULT
from scripts.build_fork_archive import load_fork_archive
from scripts.eval_spatial_scoreboard import SPATIAL_ACTION_NAMES
from scripts.test_dfa_feasibility import (
    AI_HIST_START,
    NUM_TOWER_SLOTS,
    OWN_TOWERS_START,
    SENT_HIST_START,
    TOWER_FEAT_DIM,
    _bf16_u16_to_f32,
    build_oracle_role_priority,
    decode_bloon_hist,
)


@dataclass
class SkillRoot:
    skill: str
    opp_name: str
    snapshot: Any
    h_p0: torch.Tensor              # (gru_dim,) float32 CPU
    hc_p0: torch.Tensor             # (gru_dim,) float32 CPU
    h_p1: Optional[torch.Tensor]    # (gru_dim,) float32 CPU or None
    round: int
    place_type: int = 0             # For placement skill: 1=Dart, 3=Ace


def _gumbel_noise(shape: Tuple[int, ...], device: torch.device, gen: torch.Generator) -> torch.Tensor:
    u = torch.empty(shape, dtype=torch.float32, device=device)
    u.uniform_(1e-6, 1.0 - 1e-6, generator=gen)
    return -torch.log(-torch.log(u))


@torch.no_grad()
def _act_v4_crn_step(
    model: SpatialDFAGruPolicy,
    env: btdb_env.VecOffsideEnv,
    player_idx: int,
    obs_act_g: torch.Tensor,            # (S, 994)
    obs_priv_g: Optional[torch.Tensor], # (S, 994) or None
    tm_g: torch.Tensor,                 # (S, 45) bool
    mids_g: torch.Tensor,               # (S,) int64
    k_table: torch.Tensor,              # (M, 3, 1200, 64)
    h: torch.Tensor,                    # (1, S, gru_dim)
    hc: Optional[torch.Tensor],         # (1, S, gru_dim) or None
    bit_masks_64: torch.Tensor,
    g_type: torch.Tensor,               # (S, 45) f32 CRN Gumbel
    g_coarse: torch.Tensor,             # (S, 1200) f32 CRN Gumbel
    g_fine: torch.Tensor,               # (S, 64) f32 CRN Gumbel
    amp_dtype: torch.dtype,
    forced_at: Optional[torch.Tensor] = None,
    forced_ac: Optional[torch.Tensor] = None,
    forced_af: Optional[torch.Tensor] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, torch.Tensor, Optional[torch.Tensor]]:
    S = obs_act_g.shape[0]
    dev = obs_act_g.device
    use_cuda = dev.type == "cuda"

    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
        t_logits, h_out, h_new = model.forward_trunk_step_actor_only(obs_act_g, h)
        if obs_priv_g is not None and hc is not None:
            _, hc_new = model.forward_critic_step(obs_priv_g, hc)
        else:
            hc_new = hc

    if forced_at is not None:
        at_g = forced_at
    else:
        at_g = (t_logits.float().masked_fill(~tm_g, -1e9) + g_type).argmax(dim=-1)

    if forced_ac is not None and forced_af is not None:
        ac_g = forced_ac
        af_g = forced_af
    else:
        ac_g = torch.zeros((S,), dtype=torch.int64, device=dev)
        af_g = torch.zeros((S,), dtype=torch.int64, device=dev)
        pl_mask = (at_g >= 1) & (at_g <= 3)
        pl_idx = torch.nonzero(pl_mask, as_tuple=False).squeeze(-1)
        if pl_idx.numel() > 0:
            k_pl = int(pl_idx.numel())
            pl_cpu = pl_idx.cpu().numpy().astype(np.int64)
            slots_g = at_g.index_select(0, pl_idx) - 1
            slots_cpu = slots_g.cpu().numpy().astype(np.int64)

            cb_buf = np.empty((k_pl, SPATIAL_WORDS), dtype=np.int64)
            env.get_spatial_coarse_bits_into(player_idx, pl_cpu, slots_cpu, cb_buf)
            cb_g = torch.from_numpy(cb_buf).to(dev)
            c_mask = unpack_u64_bits_1200(cb_g, bit_masks_64)

            h_pl = h_out.index_select(0, pl_idx)
            m_pl = mids_g.index_select(0, pl_idx)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                c_logits = model.coarse_logits_for_placements(h_pl, slots_g, m_pl, k_table)
            if forced_ac is not None:
                c_sel = forced_ac.index_select(0, pl_idx)
            else:
                c_sel = (c_logits.float().masked_fill(~c_mask, -1e9) + g_coarse.index_select(0, pl_idx)).argmax(dim=-1)

            c_sel_cpu = c_sel.cpu().numpy().astype(np.int64)
            fb_buf = np.empty((k_pl,), dtype=np.int64)
            env.get_spatial_fine_bits_into(player_idx, pl_cpu, slots_cpu, c_sel_cpu, fb_buf)
            fb_g = torch.from_numpy(fb_buf).to(dev)
            f_mask = unpack_u64_bits_64(fb_g, bit_masks_64)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                f_logits = model.fine_logits_for_placements(h_pl, slots_g, m_pl, c_sel, k_table)
            f_sel = (f_logits.float().masked_fill(~f_mask, -1e9) + g_fine.index_select(0, pl_idx)).argmax(dim=-1)

            ac_g.index_copy_(0, pl_idx, c_sel)
            af_g.index_copy_(0, pl_idx, f_sel)

    out_cpu = torch.stack((at_g, ac_g, af_g), dim=0).cpu().numpy()
    return (
        np.ascontiguousarray(out_cpu[0], dtype=np.int64),
        np.ascontiguousarray(out_cpu[1], dtype=np.int64),
        np.ascontiguousarray(out_cpu[2], dtype=np.int64),
        h_new,
        hc_new,
    )


def _select_skill_type_candidates(
    skill: str,
    tm_row: np.ndarray,
    prior_logits: np.ndarray,
    K: int,
) -> Tuple[List[int], List[bool]]:
    """
    Constructs up to `K` distinct legal v4 action types tailored to each skill's strategic axes.
    """
    if skill == "farming":
        prio = [6, 2, 0, 1, 4, 5, 7, 3]
        chosen = [a for a in prio if tm_row[a]][:K]
    elif skill == "defense":
        prio = [1, 4, 5, 3, 9, 16, 41, 0, 8, 10, 44, 42]
        chosen = [a for a in prio if tm_row[a]][:K]
    elif skill == "micro":
        prio = [14, 15, 10, 16, 44, 0, 43, 9, 5, 41, 11]
        chosen = [a for a in prio if tm_row[a]][:K]
    elif skill == "lategame":
        # Balanced buckets: defense/micro, counter-rush, farming/scaling
        buckets = [
            [15, 14, 9, 3, 16],          # Defend / Micro
            [40, 39, 38, 37, 36, 17],    # Counter-rush MOAB/BFB/ZOMG + BloonBoost
            [6, 7, 2, 0],                # Farm / BRF / Save
        ]
        chosen = []
        seen = set()
        # Take top 2-3 legal per bucket first so every strategic axis is represented
        for round_pick in range(3):
            for bkt in buckets:
                for a in bkt:
                    if tm_row[a] and a not in seen:
                        chosen.append(a)
                        seen.add(a)
                        break
                if len(chosen) >= K:
                    break
            if len(chosen) >= K:
                break
        # Ensure Noop(0) is always included as baseline reference
        if 0 not in seen and tm_row[0]:
            if len(chosen) < K:
                chosen.append(0)
            else:
                chosen[-1] = 0
            seen.add(0)
        # Fill remaining slots from highest-logit legal actions
        if len(chosen) < K:
            order = np.argsort(-prior_logits)
            for a in order.tolist():
                if tm_row[a] and a not in seen:
                    chosen.append(int(a))
                    seen.add(int(a))
                    if len(chosen) >= K:
                        break
    else:
        raise ValueError(f"Unexpected non-placement skill: {skill}")

    # Guarantee policy's top-1 legal action is in the candidate set so beat-base metric is exact!
    masked_l = np.where(tm_row, prior_logits, -1e9)
    top1 = int(np.argmax(masked_l))
    if top1 not in chosen:
        if len(chosen) < K:
            chosen.append(top1)
        else:
            chosen[-1] = top1

    valid = [True] * len(chosen)
    while len(chosen) < K:
        chosen.append(chosen[0])
        valid.append(False)
    return chosen, valid


def _oracle_coarse_lists(map_path: str, data_dir: str, cell_w: float, cell_h: float) -> Dict[int, List[int]]:
    """Precomputes deduplicated oracle coarse-cell priority lists for Dart (slot 0) and Ace (slot 2)."""
    oracle = btdb_env.compute_placement_oracle(
        map_path=map_path, data_dir=data_dir, grid_step=8.0, top_k=64, min_dist_px=24.0
    )

    def _xy_to_cells(arr: np.ndarray) -> List[int]:
        out: List[int] = []
        seen = set()
        for row in arr:
            gx = max(0, min(SPATIAL_W - 1, int(float(row[0]) / cell_w)))
            gy = max(0, min(SPATIAL_H - 1, int(float(row[1]) / cell_h)))
            c = gy * SPATIAL_W + gx
            if c not in seen:
                seen.add(c)
                out.append(c)
        return out

    # Interleave dart_trip, dart_jugg, dart_smfc top-K so all Dart roles get oracle coverage
    dt = _xy_to_cells(np.asarray(oracle["dart_trip"]["top_k"], dtype=np.float32))
    dj = _xy_to_cells(np.asarray(oracle["dart_jugg"]["top_k"], dtype=np.float32))
    ds = _xy_to_cells(np.asarray(oracle["dart_smfc"]["top_k"], dtype=np.float32))
    dart_cells: List[int] = []
    seen_d = set()
    for i in range(max(len(dt), len(dj), len(ds))):
        for lst in (dt, dj, ds):
            if i < len(lst) and lst[i] not in seen_d:
                seen_d.add(lst[i])
                dart_cells.append(lst[i])

    ace_cells = _xy_to_cells(np.asarray(oracle["ace_ods"]["top_k"], dtype=np.float32))
    return {0: dart_cells, 2: ace_cells}


@torch.no_grad()
def harvest_live_roots(
    pol: SpatialDFAGruPolicy,
    s2r_pol: torch.Tensor,
    opp_name: str,
    opp_model: Optional[SpatialDFAGruPolicy],
    opp_s2r: Optional[torch.Tensor],
    bot_mode: int,
    quotas: Dict[str, int],
    data_dir: str,
    map_path: str,
    frame_skip: int,
    max_ticks: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    seed: int,
    batch_size: int = 64,
    max_steps: int = 1600,
) -> Dict[str, List[SkillRoot]]:
    """
    Runs live `v4_skill_bc` trajectories against `opp_name` to harvest authentic,
    recurrent-stateful roots for `placement`, `farming`, `defense`, and `micro`.
    """
    out: Dict[str, List[SkillRoot]] = {k: [] for k in ("placement", "farming", "defense", "micro")}
    if all(v <= 0 for v in quotas.values()):
        return out

    is_bot = (opp_model is None)
    env = btdb_env.VecOffsideEnv(
        data_dir, batch_size, frame_skip, max_ticks, bot_mode if is_bot else 0,
        0.0, False, [map_path], 0, True, False, int(seed) & 0xFFFFFFFFFFFFFFFF,
    )
    bit_masks_64 = _make_bit_masks_64(device)
    swap_cols = _make_v4_swap_cols(device)
    sp_tab = torch.from_numpy(env.map_spatial_table()).to(device, dtype=amp_dtype)
    k_p0 = pol.encode_coarse_table(sp_tab)
    k_p1 = opp_model.encode_coarse_table(sp_tab) if opp_model is not None else None

    obs0 = np.empty((batch_size, V4_OBS_DIM), dtype=np.uint16)
    tm0 = np.empty((batch_size, SPATIAL_NUM_TYPES), dtype=np.bool_)
    obs1_c = np.empty((batch_size, OBS_GLOBAL_DIM), dtype=np.uint16) if not is_bot else None
    tm1 = np.empty((batch_size, SPATIAL_NUM_TYPES), dtype=np.bool_) if not is_bot else None
    mids = np.empty((batch_size,), dtype=np.int64)
    rew = np.empty((batch_size,), dtype=np.float32)
    done = np.empty((batch_size,), dtype=np.float32)
    rnd = np.empty((batch_size,), dtype=np.int32)
    win = np.empty((batch_size,), dtype=np.int32)
    o1_full = torch.empty((batch_size, V4_OBS_DIM), dtype=amp_dtype, device=device) if not is_bot else None

    env.reset_spatial_into_bf16(obs0, tm0, None, obs_p1=obs1_c, type_mask_p1=tm1, map_ids=mids)
    h0 = pol.init_hidden(batch_size, device, dtype=amp_dtype)
    hc0 = pol.init_critic_hidden(batch_size, device, dtype=amp_dtype)
    assert hc0 is not None
    h1 = opp_model.init_hidden(batch_size, device, dtype=amp_dtype) if opp_model is not None else None

    cooldown = {k: np.zeros(batch_size, dtype=np.int32) for k in ("placement", "farming", "defense", "micro")}

    for step in range(max_steps):
        if all(len(out[k]) >= quotas[k] for k in quotas):
            break

        o0_f32 = _bf16_u16_to_f32(obs0)
        for k in cooldown:
            cooldown[k] = np.maximum(0, cooldown[k] - 1)

        # Check root triggers BEFORE stepping (using current h0, hc0, h1!)
        for i in range(batch_size):
            r = int(round(float(o0_f32[i, 0]) * 40.0))
            cash = max(0.0, math.exp(float(o0_f32[i, 7]) * 12.0) - 1.0)

            # 1. Placement root (R1-R12 Dart/Jugg or Ace)
            if quotas.get("placement", 0) > len(out["placement"]) and cooldown["placement"][i] == 0 and 1 <= r <= 12:
                # Count own darts & aces
                n_dart = n_ace = 0
                for s in range(NUM_TOWER_SLOTS):
                    b = OWN_TOWERS_START + s * TOWER_FEAT_DIM
                    if o0_f32[i, b] > 0.5:
                        if o0_f32[i, b + 1] > 0.5:
                            n_dart += 1
                        elif o0_f32[i, b + 3] > 0.5:
                            n_ace += 1
                pl_t = 0
                if r >= 10 and tm0[i, 3] and n_ace < 2 and (len(out["placement"]) % 4 == 3):
                    pl_t = 3
                elif tm0[i, 1] and n_dart < 6:
                    pl_t = 1
                if pl_t > 0:
                    out["placement"].append(SkillRoot(
                        skill="placement", opp_name=opp_name, snapshot=env.snapshot_env(i),
                        h_p0=h0[0, i].detach().float().cpu().clone(),
                        hc_p0=hc0[0, i].detach().float().cpu().clone(),
                        h_p1=h1[0, i].detach().float().cpu().clone() if h1 is not None else None,
                        round=r, place_type=pl_t,
                    ))
                    cooldown["placement"][i] = 28

            # 2. Farming root (R2-R15, cash >= $400, Farm/UpgFarmP1 legal)
            if quotas.get("farming", 0) > len(out["farming"]) and cooldown["farming"][i] == 0 and 2 <= r <= 15:
                if cash >= 400.0 and (tm0[i, 6] or tm0[i, 2]):
                    n_leg = sum(1 for a in (6, 2, 0, 1, 4, 5, 7, 3) if tm0[i, a])
                    if n_leg >= 3:
                        out["farming"].append(SkillRoot(
                            skill="farming", opp_name=opp_name, snapshot=env.snapshot_env(i),
                            h_p0=h0[0, i].detach().float().cpu().clone(),
                            hc_p0=hc0[0, i].detach().float().cpu().clone(),
                            h_p1=h1[0, i].detach().float().cpu().clone() if h1 is not None else None,
                            round=r,
                        ))
                        cooldown["farming"][i] = 35

            # 3. Defense root (R10-R18 active incoming rush)
            if quotas.get("defense", 0) > len(out["defense"]) and cooldown["defense"][i] == 0 and 10 <= r <= 18:
                sent = decode_bloon_hist(o0_f32[i, SENT_HIST_START : SENT_HIST_START + 96])
                if sent["rbe"] >= 35.0 or sent["has_lead"] or sent["has_regrow"] or sent["max_layer"] >= 8 or sent["moab_hp"] > 10.0:
                    n_leg = sum(1 for a in (1, 4, 5, 3, 9, 16, 41, 0, 8, 10, 44) if tm0[i, a])
                    if n_leg >= 4:
                        out["defense"].append(SkillRoot(
                            skill="defense", opp_name=opp_name, snapshot=env.snapshot_env(i),
                            h_p0=h0[0, i].detach().float().cpu().clone(),
                            hc_p0=hc0[0, i].detach().float().cpu().clone(),
                            h_p1=h1[0, i].detach().float().cpu().clone() if h1 is not None else None,
                            round=r,
                        ))
                        cooldown["defense"][i] = 30

            # 4. Micro root (R17-R28 MOAB/BFB/ZOMG/Ceramic high threat + ability/micro legal)
            if quotas.get("micro", 0) > len(out["micro"]) and cooldown["micro"][i] == 0 and 17 <= r <= 28:
                sent = decode_bloon_hist(o0_f32[i, SENT_HIST_START : SENT_HIST_START + 96])
                ai = decode_bloon_hist(o0_f32[i, AI_HIST_START : AI_HIST_START + 96])
                threat = (
                    (sent["moab_hp"] + ai["moab_hp"] >= 50.0)
                    or (sent["max_layer"] >= 9 and sent["rbe"] >= 70.0)
                    or (ai["max_layer"] >= 10 and ai["rbe"] >= 100.0)
                    or (sent["rbe"] >= 140.0)
                )
                has_micro_opt = bool(tm0[i, 14] or tm0[i, 15] or tm0[i, 16] or tm0[i, 10] or tm0[i, 43])
                if threat and has_micro_opt:
                    n_leg = sum(1 for a in (14, 15, 10, 16, 44, 0, 43, 9, 5, 41) if tm0[i, a])
                    if n_leg >= 3:
                        out["micro"].append(SkillRoot(
                            skill="micro", opp_name=opp_name, snapshot=env.snapshot_env(i),
                            h_p0=h0[0, i].detach().float().cpu().clone(),
                            hc_p0=hc0[0, i].detach().float().cpu().clone(),
                            h_p1=h1[0, i].detach().float().cpu().clone() if h1 is not None else None,
                            round=r,
                        ))
                        cooldown["micro"][i] = 25

        # Advance policy & opponent 1 step
        o0_priv = torch.from_numpy(obs0).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
        o0_act = apply_sim2real_obs_mask(o0_priv, s2r_pol)
        tm0_g = torch.from_numpy(tm0).to(device, non_blocking=True)
        mi_g = torch.from_numpy(mids).to(device, non_blocking=True)
        at0, ac0, af0, _, _, _, _, _, h0, _, _ = act_spatial_batch(
            pol, env, 0, None, o0_act, tm0_g, None, mi_g, k_p0, h0, bit_masks_64, greedy=False, amp_dtype=amp_dtype
        )
        _, hc0 = pol.forward_critic_step(o0_priv, hc0)

        at1 = ac1 = af1 = None
        if not is_bot:
            assert opp_model is not None and k_p1 is not None and h1 is not None and o1_full is not None and obs1_c is not None and tm1 is not None
            o1_g28 = torch.from_numpy(obs1_c).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
            o1_full[:, :OBS_GLOBAL_DIM].copy_(o1_g28)
            torch.index_select(o0_priv, 1, swap_cols, out=o1_full[:, OBS_GLOBAL_DIM:])
            o1_act = apply_sim2real_obs_mask(o1_full, opp_s2r) if opp_s2r is not None else o1_full
            tm1_g = torch.from_numpy(tm1).to(device, non_blocking=True)
            at1, ac1, af1, _, _, _, _, _, h1, _, _ = act_spatial_batch(
                opp_model, env, 1, None, o1_act, tm1_g, None, mi_g, k_p1, h1, bit_masks_64, greedy=False, amp_dtype=amp_dtype
            )

        env.step_spatial_into_bf16(
            at0, ac0, af0, at1, ac1, af1,
            obs0, tm0, None, rew, done, rnd, win,
            obs_p1=obs1_c, type_mask_p1=tm1, map_ids=mids,
        )
        d_b = done > 0.5
        if d_b.any():
            dg = torch.from_numpy(d_b).to(device)
            h0[:, dg, :] = 0.0
            hc0[:, dg, :] = 0.0
            if h1 is not None:
                h1[:, dg, :] = 0.0
            for k in cooldown:
                cooldown[k][d_b] = 0

    return out


@torch.no_grad()
def harvest_archive_roots(
    pol: SpatialDFAGruPolicy,
    s2r_pol: torch.Tensor,
    opp_name: str,
    opp_model: SpatialDFAGruPolicy,
    opp_s2r: Optional[torch.Tensor],
    snaps_pool: List[Any],
    skill: str,
    target_n: int,
    data_dir: str,
    map_path: str,
    frame_skip: int,
    max_ticks: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    seed: int,
    burnin_steps: int = 3,
) -> List[SkillRoot]:
    """
    Harvests late-game (R20-R30) or high-threat micro roots strictly from the training prefix
    of `offside_dfa_brf_r14_35_v4.btdbarch` after a short recurrent burn-in so `(h_p0, hc_p0, h_p1)` are warm.
    """
    if target_n <= 0:
        return []
    rng = np.random.default_rng(seed)
    n_pick = min(len(snaps_pool), target_n * 2 if skill == "micro" else target_n)
    sel_idx = rng.choice(len(snaps_pool), size=n_pick, replace=False)
    sel_snaps = [snaps_pool[int(i)] for i in sel_idx]

    bit_masks_64 = _make_bit_masks_64(device)
    swap_cols = _make_v4_swap_cols(device)
    out: List[SkillRoot] = []
    batch_size = 64

    for off in range(0, len(sel_snaps), batch_size):
        if len(out) >= target_n:
            break
        chunk = sel_snaps[off : off + batch_size]
        B = len(chunk)
        env = btdb_env.VecOffsideEnv(
            data_dir, B, frame_skip, max_ticks, 0, 0.0, False, [map_path], 0, True, False,
            (seed + off * 31) & 0xFFFFFFFFFFFFFFFF,
        )
        sp_tab = torch.from_numpy(env.map_spatial_table()).to(device, dtype=amp_dtype)
        k_p0 = pol.encode_coarse_table(sp_tab)
        k_p1 = opp_model.encode_coarse_table(sp_tab)

        obs0 = np.empty((B, V4_OBS_DIM), dtype=np.uint16)
        tm0 = np.empty((B, SPATIAL_NUM_TYPES), dtype=np.bool_)
        obs1_c = np.empty((B, OBS_GLOBAL_DIM), dtype=np.uint16)
        tm1 = np.empty((B, SPATIAL_NUM_TYPES), dtype=np.bool_)
        mids = np.empty((B,), dtype=np.int64)
        rew = np.empty((B,), dtype=np.float32)
        done = np.empty((B,), dtype=np.float32)
        rnd = np.empty((B,), dtype=np.int32)
        win = np.empty((B,), dtype=np.int32)
        o1_full = torch.empty((B, V4_OBS_DIM), dtype=amp_dtype, device=device)

        env.restore_groups_from_snapshots(chunk, 1)
        env.extract_obs_spatial_into_bf16(obs0, tm0, None, obs_p1=obs1_c, type_mask_p1=tm1, map_ids=mids)

        h0 = pol.init_hidden(B, device, dtype=amp_dtype)
        hc0 = pol.init_critic_hidden(B, device, dtype=amp_dtype)
        assert hc0 is not None
        h1 = opp_model.init_hidden(B, device, dtype=amp_dtype)
        alive = np.ones(B, dtype=bool)
        captured = np.zeros(B, dtype=bool)

        steps_run = 45 if skill == "micro" else burnin_steps
        for st in range(steps_run + 1):
            o0_f32 = _bf16_u16_to_f32(obs0)
            if (skill == "lategame" and st == burnin_steps) or (skill == "micro" and st >= burnin_steps):
                for i in range(B):
                    if not alive[i] or captured[i] or len(out) >= target_n:
                        continue
                    r = int(round(float(o0_f32[i, 0]) * 40.0))
                    if skill == "micro":
                        sent = decode_bloon_hist(o0_f32[i, SENT_HIST_START : SENT_HIST_START + 96])
                        ai = decode_bloon_hist(o0_f32[i, AI_HIST_START : AI_HIST_START + 96])
                        threat = (sent["moab_hp"] + ai["moab_hp"] >= 50.0) or (ai["max_layer"] >= 10 and ai["rbe"] >= 100.0) or (sent["rbe"] >= 120.0)
                        has_opt = bool(tm0[i, 14] or tm0[i, 15] or tm0[i, 16] or tm0[i, 10] or tm0[i, 43])
                        if not (threat and has_opt):
                            continue
                    out.append(SkillRoot(
                        skill=skill, opp_name=opp_name, snapshot=env.snapshot_env(i),
                        h_p0=h0[0, i].detach().float().cpu().clone(),
                        hc_p0=hc0[0, i].detach().float().cpu().clone(),
                        h_p1=h1[0, i].detach().float().cpu().clone(),
                        round=r,
                    ))
                    captured[i] = True
                if skill == "lategame" or len(out) >= target_n:
                    break

            o0_priv = torch.from_numpy(obs0).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
            o0_act = apply_sim2real_obs_mask(o0_priv, s2r_pol)
            o1_g28 = torch.from_numpy(obs1_c).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
            o1_full[:, :OBS_GLOBAL_DIM].copy_(o1_g28)
            torch.index_select(o0_priv, 1, swap_cols, out=o1_full[:, OBS_GLOBAL_DIM:])
            o1_act = apply_sim2real_obs_mask(o1_full, opp_s2r) if opp_s2r is not None else o1_full
            tm0_g = torch.from_numpy(tm0).to(device, non_blocking=True)
            tm1_g = torch.from_numpy(tm1).to(device, non_blocking=True)
            mi_g = torch.from_numpy(mids).to(device, non_blocking=True)

            at0, ac0, af0, _, _, _, _, _, h0, _, _ = act_spatial_batch(
                pol, env, 0, None, o0_act, tm0_g, None, mi_g, k_p0, h0, bit_masks_64, greedy=False, amp_dtype=amp_dtype
            )
            _, hc0 = pol.forward_critic_step(o0_priv, hc0)
            at1, ac1, af1, _, _, _, _, _, h1, _, _ = act_spatial_batch(
                opp_model, env, 1, None, o1_act, tm1_g, None, mi_g, k_p1, h1, bit_masks_64, greedy=False, amp_dtype=amp_dtype
            )
            env.step_spatial_into_bf16(
                at0, ac0, af0, at1, ac1, af1,
                obs0, tm0, None, rew, done, rnd, win,
                obs_p1=obs1_c, type_mask_p1=tm1, map_ids=mids,
            )
            alive &= (done <= 0.5)

    return out


@torch.no_grad()
def evaluate_counterfactual_batch(
    roots: List[SkillRoot],
    skill: str,
    pol: SpatialDFAGruPolicy,
    s2r_pol: torch.Tensor,
    opp_model: Optional[SpatialDFAGruPolicy],
    opp_s2r: Optional[torch.Tensor],
    bot_mode: int,
    oracle_coarse: Dict[int, List[int]],
    K: int,
    R: int,
    H: int,
    c_visit: float,
    life_tiebreak: float,
    data_dir: str,
    map_path: str,
    frame_skip: int,
    max_ticks: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    seed: int,
) -> List[Dict[str, Any]]:
    """
    Runs Rayon-batched CRN counterfactual rollouts over `B = len(roots)` roots:
    `S = B * R * K` parallel envs cloned via `restore_groups_from_snapshots`.
    Returns a list of verified supervision records (one per root).
    """
    B = len(roots)
    if B == 0:
        return []
    is_bot = (opp_model is None)
    G = R * K
    S = B * G

    env = btdb_env.VecOffsideEnv(
        data_dir, S, frame_skip, max_ticks, bot_mode if is_bot else 0,
        0.0, False, [map_path], 0, True, False, int(seed) & 0xFFFFFFFFFFFFFFFF,
    )
    bit_masks_64 = _make_bit_masks_64(device)
    swap_cols = _make_v4_swap_cols(device)
    sp_tab = torch.from_numpy(env.map_spatial_table()).to(device, dtype=amp_dtype)
    k_p0 = pol.encode_coarse_table(sp_tab)
    k_p1 = opp_model.encode_coarse_table(sp_tab) if opp_model is not None else None

    env.restore_groups_from_snapshots([rt.snapshot for rt in roots], G)

    obs0 = np.empty((S, V4_OBS_DIM), dtype=np.uint16)
    tm0 = np.empty((S, SPATIAL_NUM_TYPES), dtype=np.bool_)
    obs1_c = np.empty((S, OBS_GLOBAL_DIM), dtype=np.uint16) if not is_bot else None
    tm1 = np.empty((S, SPATIAL_NUM_TYPES), dtype=np.bool_) if not is_bot else None
    mids = np.empty((S,), dtype=np.int64)
    rew = np.empty((S,), dtype=np.float32)
    done = np.empty((S,), dtype=np.float32)
    rnd = np.empty((S,), dtype=np.int32)
    win = np.empty((S,), dtype=np.int32)
    o1_full = torch.empty((S, V4_OBS_DIM), dtype=amp_dtype, device=device) if not is_bot else None

    env.extract_obs_spatial_into_bf16(obs0, tm0, None, obs_p1=obs1_c, type_mask_p1=tm1, map_ids=mids)

    root_slots = np.arange(0, S, G, dtype=np.int64)
    obs_priv_root = torch.from_numpy(obs0[root_slots]).view(torch.bfloat16).to(device, dtype=amp_dtype)
    obs_act_root = apply_sim2real_obs_mask(obs_priv_root, s2r_pol)
    tm_root_np = tm0[root_slots].copy()
    tm_root = torch.from_numpy(tm_root_np).to(device)
    mids_root = torch.from_numpy(mids[root_slots]).to(device)
    lives_0 = obs_priv_root[:, 9].float()  # (B,) normalized own lives (obs[9] = me.lives / 150.0)

    h_root = torch.stack([rt.h_p0 for rt in roots], dim=0).unsqueeze(0).to(device, dtype=amp_dtype)
    hc_root = torch.stack([rt.hc_p0 for rt in roots], dim=0).unsqueeze(0).to(device, dtype=amp_dtype)

    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
        root_t_logits, root_h_out, _ = pol.forward_trunk_step_actor_only(obs_act_root, h_root)
        root_raw_v, _ = pol.forward_critic_step(obs_priv_root, hc_root)
        root_v = pol.value_from_raw(root_raw_v)

    root_t_logits_np = root_t_logits.float().cpu().numpy()

    # Build step-0 forced candidate actions: (B, K)
    cand_at = torch.zeros((B, K), dtype=torch.int64, device=device)
    cand_ac = torch.zeros((B, K), dtype=torch.int64, device=device)
    cand_af = torch.zeros((B, K), dtype=torch.int64, device=device)
    cand_valid = torch.zeros((B, K), dtype=torch.bool, device=device)
    base_top1_k = np.zeros((B,), dtype=np.int64)

    root_cb_store: Optional[np.ndarray] = None
    root_place_slots = np.zeros((B,), dtype=np.int64)
    prior_scores_k = torch.zeros((B, K), dtype=torch.float32, device=device)

    if skill == "placement":
        # Fetch live coarse bitmasks at all B roots for each root's target tower slot (Dart=0 or Ace=2)
        root_place_types = np.asarray([rt.place_type for rt in roots], dtype=np.int64)
        root_place_slots = root_place_types - 1
        cb_root_np = np.empty((B, SPATIAL_WORDS), dtype=np.int64)
        env.get_spatial_coarse_bits_into(0, root_slots, root_place_slots, cb_root_np)
        root_cb_store = cb_root_np.copy()
        cb_root_g = torch.from_numpy(cb_root_np).to(device)
        c_mask_root = unpack_u64_bits_1200(cb_root_g, bit_masks_64)  # (B, 1200) bool

        slots_g = torch.from_numpy(root_place_slots).to(device)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
            c_logits_root = pol.coarse_logits_for_placements(root_h_out, slots_g, mids_root, k_p0)
        c_logits_m = c_logits_root.float().masked_fill(~c_mask_root, -1e9)
        c_logits_np = c_logits_m.cpu().numpy()
        c_mask_np = c_mask_root.cpu().numpy()

        # Choose K=16 diverse legal coarse cells per root: top-8 oracle + top-8 policy
        chosen_cells_np = np.zeros((B, K), dtype=np.int64)
        valid_np = np.zeros((B, K), dtype=np.bool_)
        for b in range(B):
            slot = int(root_place_slots[b])
            legal_c = np.flatnonzero(c_mask_np[b])
            if legal_c.size == 0:
                continue
            pol_order = np.argsort(-c_logits_np[b])
            pol_top1 = int(pol_order[0])
            picks: List[int] = [pol_top1]
            seen = {pol_top1}
            # Up to 8 oracle spots
            for c in oracle_coarse.get(slot, []):
                if c_mask_np[b, c] and c not in seen:
                    picks.append(int(c))
                    seen.add(int(c))
                    if len(picks) >= (K // 2 + 1):
                        break
            # Up to K total from policy top-K
            for c in pol_order.tolist():
                if not c_mask_np[b, c]:
                    break
                if c not in seen:
                    picks.append(int(c))
                    seen.add(int(c))
                    if len(picks) >= K:
                        break
            n_p = len(picks)
            base_top1_k[b] = 0  # picks[0] is policy's exact top-1 legal coarse spot!
            for k_i in range(K):
                if k_i < n_p:
                    chosen_cells_np[b, k_i] = picks[k_i]
                    valid_np[b, k_i] = True
                else:
                    chosen_cells_np[b, k_i] = picks[0]
                    valid_np[b, k_i] = False

        # Resolve policy argmax legal fine sub-pixel for every (b, k)
        bk_env = np.repeat(root_slots, K)
        bk_slot = np.repeat(root_place_slots, K)
        bk_c = chosen_cells_np.reshape(-1)
        fb_bk = np.empty((B * K,), dtype=np.int64)
        env.get_spatial_fine_bits_into(0, bk_env, bk_slot, bk_c, fb_bk)
        f_mask_bk = unpack_u64_bits_64(torch.from_numpy(fb_bk).to(device), bit_masks_64)

        bk_h = root_h_out.repeat_interleave(K, dim=0)
        bk_sl_g = torch.from_numpy(bk_slot).to(device)
        bk_m_g = mids_root.repeat_interleave(K, dim=0)
        bk_c_g = torch.from_numpy(bk_c).to(device)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
            f_logits_bk = pol.fine_logits_for_placements(bk_h, bk_sl_g, bk_m_g, bk_c_g, k_p0)
        bk_f_g = f_logits_bk.float().masked_fill(~f_mask_bk, -1e9).argmax(dim=-1)

        cand_at = torch.from_numpy(root_place_types).to(device).unsqueeze(1).expand(B, K).contiguous()
        cand_ac = bk_c_g.view(B, K)
        cand_af = bk_f_g.view(B, K)
        cand_valid = torch.from_numpy(valid_np).to(device)
        prior_scores_k = c_logits_m.gather(1, cand_ac)
    else:
        # Non-placement skills: K distinct legal action types
        cat_np = np.zeros((B, K), dtype=np.int64)
        val_np = np.zeros((B, K), dtype=np.bool_)
        for b in range(B):
            picks, vflags = _select_skill_type_candidates(skill, tm_root_np[b], root_t_logits_np[b], K)
            cat_np[b] = picks
            val_np[b] = vflags
            masked_l = np.where(tm_root_np[b], root_t_logits_np[b], -1e9)
            top1_a = int(np.argmax(masked_l))
            base_top1_k[b] = int(picks.index(top1_a))
        cand_at = torch.from_numpy(cat_np).to(device)
        cand_valid = torch.from_numpy(val_np).to(device)
        prior_scores_k = root_t_logits.float().gather(1, cand_at)

        # Resolve argmax legal (coarse, fine) for any placement candidate types (1, 2, 3)
        flat_at = cand_at.reshape(-1)
        pl_bk = torch.nonzero((flat_at >= 1) & (flat_at <= 3), as_tuple=False).squeeze(-1)
        if pl_bk.numel() > 0:
            bk_b = (pl_bk // K).cpu().numpy().astype(np.int64)
            pl_env = root_slots[bk_b]
            pl_sl = (flat_at.index_select(0, pl_bk) - 1).cpu().numpy().astype(np.int64)
            cb_pl = np.empty((pl_bk.numel(), SPATIAL_WORDS), dtype=np.int64)
            env.get_spatial_coarse_bits_into(0, pl_env, pl_sl, cb_pl)
            c_mask_pl = unpack_u64_bits_1200(torch.from_numpy(cb_pl).to(device), bit_masks_64)

            h_pl = root_h_out.index_select(0, pl_bk // K)
            sl_g = torch.from_numpy(pl_sl).to(device)
            m_pl = mids_root.index_select(0, pl_bk // K)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                cl_pl = pol.coarse_logits_for_placements(h_pl, sl_g, m_pl, k_p0)
            c_sel = cl_pl.float().masked_fill(~c_mask_pl, -1e9).argmax(dim=-1)

            fb_pl = np.empty((pl_bk.numel(),), dtype=np.int64)
            env.get_spatial_fine_bits_into(0, pl_env, pl_sl, c_sel.cpu().numpy().astype(np.int64), fb_pl)
            f_mask_pl = unpack_u64_bits_64(torch.from_numpy(fb_pl).to(device), bit_masks_64)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                fl_pl = pol.fine_logits_for_placements(h_pl, sl_g, m_pl, c_sel, k_p0)
            f_sel = fl_pl.float().masked_fill(~f_mask_pl, -1e9).argmax(dim=-1)

            cand_ac.view(-1).index_copy_(0, pl_bk, c_sel)
            cand_af.view(-1).index_copy_(0, pl_bk, f_sel)

    # Tile step-0 forced actions across (B, R, K) -> (S,)
    forced_at_0 = cand_at.unsqueeze(1).expand(B, R, K).reshape(S)
    forced_ac_0 = cand_ac.unsqueeze(1).expand(B, R, K).reshape(S)
    forced_af_0 = cand_af.unsqueeze(1).expand(B, R, K).reshape(S)

    h_p0 = h_root.repeat_interleave(G, dim=1)
    hc_p0 = hc_root.repeat_interleave(G, dim=1)
    if not is_bot:
        assert opp_model is not None
        h_p1 = torch.stack(
            [rt.h_p1 if rt.h_p1 is not None else torch.zeros(opp_model.gru_dim) for rt in roots], dim=0
        ).unsqueeze(0).to(device, dtype=amp_dtype).repeat_interleave(G, dim=1)
    else:
        h_p1 = None

    ep_done = torch.zeros((S,), dtype=torch.bool, device=device)
    term_val = torch.full((S,), 0.5, dtype=torch.float32, device=device)
    lives_leaf = lives_0.repeat_interleave(G)

    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed) + 4242)

    # Roll out H steps with exact shared CRN Gumbel noise across all K branches of (b, r)!
    for st in range(H):
        if ep_done.all():
            break
        o0_priv_g = torch.from_numpy(obs0).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
        o0_act_g = apply_sim2real_obs_mask(o0_priv_g, s2r_pol)
        tm0_g = torch.from_numpy(tm0).to(device, non_blocking=True)
        mi_g = torch.from_numpy(mids).to(device, non_blocking=True)

        g0_t = _gumbel_noise((B, R, 1, SPATIAL_NUM_TYPES), device, gen).expand(B, R, K, SPATIAL_NUM_TYPES).reshape(S, SPATIAL_NUM_TYPES)
        g0_c = _gumbel_noise((B, R, 1, SPATIAL_CELLS), device, gen).expand(B, R, K, SPATIAL_CELLS).reshape(S, SPATIAL_CELLS)
        g0_f = _gumbel_noise((B, R, 1, SPATIAL_FINE_CELLS), device, gen).expand(B, R, K, SPATIAL_FINE_CELLS).reshape(S, SPATIAL_FINE_CELLS)

        at0, ac0, af0, h_p0, hc_p0 = _act_v4_crn_step(
            pol, env, 0, o0_act_g, o0_priv_g, tm0_g, mi_g, k_p0, h_p0, hc_p0,
            bit_masks_64, g0_t, g0_c, g0_f, amp_dtype,
            forced_at=forced_at_0 if st == 0 else None,
            forced_ac=forced_ac_0 if st == 0 else None,
            forced_af=forced_af_0 if st == 0 else None,
        )

        at1 = ac1 = af1 = None
        if not is_bot:
            assert opp_model is not None and k_p1 is not None and h_p1 is not None and o1_full is not None and obs1_c is not None and tm1 is not None
            o1_g28 = torch.from_numpy(obs1_c).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
            o1_full[:, :OBS_GLOBAL_DIM].copy_(o1_g28)
            torch.index_select(o0_priv_g, 1, swap_cols, out=o1_full[:, OBS_GLOBAL_DIM:])
            o1_act_g = apply_sim2real_obs_mask(o1_full, opp_s2r) if opp_s2r is not None else o1_full
            tm1_g = torch.from_numpy(tm1).to(device, non_blocking=True)

            g1_t = _gumbel_noise((B, R, 1, SPATIAL_NUM_TYPES), device, gen).expand(B, R, K, SPATIAL_NUM_TYPES).reshape(S, SPATIAL_NUM_TYPES)
            g1_c = _gumbel_noise((B, R, 1, SPATIAL_CELLS), device, gen).expand(B, R, K, SPATIAL_CELLS).reshape(S, SPATIAL_CELLS)
            g1_f = _gumbel_noise((B, R, 1, SPATIAL_FINE_CELLS), device, gen).expand(B, R, K, SPATIAL_FINE_CELLS).reshape(S, SPATIAL_FINE_CELLS)

            at1, ac1, af1, h_p1, _ = _act_v4_crn_step(
                opp_model, env, 1, o1_act_g, None, tm1_g, mi_g, k_p1, h_p1, None,
                bit_masks_64, g1_t, g1_c, g1_f, amp_dtype,
            )

        env.step_spatial_into_bf16(
            at0, ac0, af0, at1, ac1, af1,
            obs0, tm0, None, rew, done, rnd, win,
            obs_p1=obs1_c, type_mask_p1=tm1, map_ids=mids,
        )

        just_done = (~ep_done) & (torch.from_numpy(done > 0.5).to(device))
        if just_done.any():
            win_g = torch.from_numpy(win.astype(np.float32)).to(device)
            y_term = torch.where(win_g > 0.5, torch.ones_like(win_g), torch.where(win_g < -0.5, torch.zeros_like(win_g), torch.full_like(win_g, 0.5)))
            term_val = torch.where(just_done, y_term, term_val)
            lives_leaf = torch.where(just_done, torch.where(win_g < -0.5, torch.zeros_like(lives_leaf), lives_leaf), lives_leaf)
            ep_done = ep_done | just_done

    # Bootstrap non-terminal leaves with privileged BCE critic V_c(s_H)
    o_leaf_priv = torch.from_numpy(obs0).view(torch.bfloat16).to(device, dtype=amp_dtype)
    assert hc_p0 is not None
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
        raw_leaf_v, _ = pol.forward_critic_step(o_leaf_priv, hc_p0)
        leaf_boot_v = pol.value_from_raw(raw_leaf_v)

    lives_now = o_leaf_priv[:, 9].float()
    lives_leaf = torch.where(ep_done, lives_leaf, lives_now)
    life_lost = (lives_0.repeat_interleave(G) - lives_leaf).clamp_min(0.0)

    leaf_val = torch.where(ep_done, term_val, leaf_boot_v)
    if life_tiebreak > 0.0:
        leaf_val_rank = leaf_val - float(life_tiebreak) * life_lost
    else:
        leaf_val_rank = leaf_val

    q_rank = leaf_val_rank.view(B, R, K).mean(dim=1)    # (B, K) for action ranking
    q_pure = leaf_val.view(B, R, K).mean(dim=1)         # (B, K) pure win-prob in [0, 1] for critic target

    v_f = cand_valid.float()
    n_v = v_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
    q_mean = (q_rank * v_f).sum(dim=-1, keepdim=True) / n_v
    q_std = (((q_rank - q_mean) * v_f).pow(2).sum(dim=-1, keepdim=True) / n_v).clamp_min(0.0).sqrt()
    q_bar = (q_rank - q_mean) / (q_std + 0.03)

    if skill == "placement":
        # Prior-anchored Gumbel policy improvement over the K evaluated legal coarse spots!
        # Preserves sharp oracle spots already learned by base policy while strictly promoting higher-Q spots.
        imp_logits = (prior_scores_k + float(c_visit) * q_bar).masked_fill(~cand_valid, -1e9)
        pi_k = F.softmax(imp_logits, dim=-1)
    else:
        # Gumbel policy improvement combining base prior + simulation Q_bar
        imp_logits = (prior_scores_k + float(c_visit) * q_bar).masked_fill(~cand_valid, -1e9)
        pi_k = F.softmax(imp_logits, dim=-1)

    v_cf = (pi_k * q_pure).sum(dim=-1).clamp(0.0, 1.0)  # (B,)

    q_rank_np = q_rank.cpu().numpy()
    cand_valid_np = cand_valid.cpu().numpy()
    cand_at_np = cand_at.cpu().numpy()
    cand_ac_np = cand_ac.cpu().numpy()
    pi_k_np = pi_k.cpu().numpy()
    v_cf_np = v_cf.cpu().numpy()
    root_v_np = root_v.cpu().numpy()
    obs_act_cpu = obs_act_root.detach().cpu()
    obs_priv_cpu = obs_priv_root.detach().cpu()

    records: List[Dict[str, Any]] = []
    for b in range(B):
        valid_ks = np.flatnonzero(cand_valid_np[b])
        if valid_ks.size < 2:
            continue
        qv = q_rank_np[b, valid_ks]
        q_spread = float(np.max(qv) - np.min(qv))
        best_k = int(valid_ks[int(np.argmax(qv))])
        bk_top1 = int(base_top1_k[b])
        beat_base = bool(q_rank_np[b, best_k] > q_rank_np[b, bk_top1] + 1e-4)

        rec: Dict[str, Any] = {
            "skill": skill,
            "round": int(roots[b].round),
            "obs_act": obs_act_cpu[b],
            "obs_priv": obs_priv_cpu[b],
            "h_init": roots[b].h_p0.clone(),
            "hc_init": roots[b].hc_p0.clone(),
            "type_mask": torch.from_numpy(tm_root_np[b].copy()),
            "v_cf": float(v_cf_np[b]),
            "v_base": float(root_v_np[b]),
            "q_spread": q_spread,
            "beat_base": beat_base,
            "best_action_name": (
                f"CoarseCell_{int(cand_ac_np[b, best_k])}"
                if skill == "placement"
                else SPATIAL_ACTION_NAMES[int(cand_at_np[b, best_k])]
            ),
            "base_action_name": (
                f"CoarseCell_{int(cand_ac_np[b, bk_top1])}"
                if skill == "placement"
                else SPATIAL_ACTION_NAMES[int(cand_at_np[b, bk_top1])]
            ),
        }
        if skill == "placement":
            assert root_cb_store is not None
            pi_coarse = torch.zeros((SPATIAL_CELLS,), dtype=torch.float32)
            for k_i in valid_ks.tolist():
                pi_coarse[int(cand_ac_np[b, k_i])] += float(pi_k_np[b, k_i])
            pi_coarse = pi_coarse / pi_coarse.sum().clamp_min(1e-8)
            rec["place_slot"] = int(root_place_slots[b])
            rec["coarse_bits"] = torch.from_numpy(root_cb_store[b].copy())
            rec["pi_coarse_cf"] = pi_coarse
            rec["pi_type_cf"] = None
        else:
            pi_type = torch.zeros((SPATIAL_NUM_TYPES,), dtype=torch.float32)
            for k_i in valid_ks.tolist():
                pi_type[int(cand_at_np[b, k_i])] += float(pi_k_np[b, k_i])
            pi_type = pi_type / pi_type.sum().clamp_min(1e-8)
            rec["place_slot"] = -1
            rec["coarse_bits"] = None
            rec["pi_coarse_cf"] = None
            rec["pi_type_cf"] = pi_type
        records.append(rec)

    return records


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Step 2B: 5-Skill Counterfactual Rollout Supervision into v4")
    p.add_argument("--base-ckpt", default="checkpoints_step2_skills/v4_skill_bc.pt")
    p.add_argument("--out-ckpt", default="checkpoints_step2_skills/v4_skill_cf.pt")
    p.add_argument("--log-file", default="logs/step2_skills/cf_supervise.log")
    p.add_argument("--roots-per-skill", type=int, default=160, help="Target verified CF roots per skill (5 x 160 = 800)")
    p.add_argument("--crn-seeds", type=int, default=4, help="R paired CRN rollout seeds per root")
    p.add_argument("--c-visit", type=float, default=2.5)
    p.add_argument("--distill-updates", type=int, default=60, help="Supervised 50% CF + 50% DAgger refinement updates")
    p.add_argument("--cf-batch-size", type=int, default=64)
    p.add_argument("--dagger-envs", type=int, default=64)
    p.add_argument("--dagger-steps", type=int, default=64)
    p.add_argument("--dagger-refresh-every", type=int, default=3)
    p.add_argument("--lr-start", type=float, default=8e-5)
    p.add_argument("--lr-end", type=float, default=2e-5)
    p.add_argument("--frame-skip", type=int, default=6)
    p.add_argument("--max-ticks", type=int, default=24000)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--map-path", default="data/maps/offside.toml")
    p.add_argument("--macro-v1-ckpt", default="checkpoints_macro_v1/v4_macro_v1/spatial_latest.pt")
    p.add_argument("--exploiter-ckpt", default="checkpoints_macro_v1/exploiter_vs_macro_v1/spatial_latest.pt")
    p.add_argument("--champ-v3-ckpt", default="checkpoints_gate4/v4_champ_v3/spatial_latest.pt")
    p.add_argument("--lategame-archive", default="data/fork_archives/offside_dfa_brf_r14_35_v4.btdbarch")
    p.add_argument("--seed", type=int, default=202602)
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    log_path = Path(args.log_file)
    tee = _TeeLogger(log_path)
    sys.stdout = tee

    try:
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)

        t0 = time.perf_counter()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        use_cuda = device.type == "cuda"
        amp_dtype = torch.bfloat16 if use_cuda else torch.float32
        sim_hash_val = str(btdb_env.sim_hash(args.data_dir, [args.map_path]))

        print(
            f"[Step2B-CF] Starting 5-Skill Counterfactual Rollout Supervision\n"
            f"  timestamp_utc={_dt.datetime.now(_dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}\n"
            f"  base_ckpt={args.base_ckpt} -> out_ckpt={args.out_ckpt}\n"
            f"  sim_hash={sim_hash_val} roots_per_skill={args.roots_per_skill} R_crn={args.crn_seeds} "
            f"distill_updates={args.distill_updates}",
            flush=True,
        )

        # Load base model (fp32 trainable + bf16 frozen rollout copy for counterfactual evaluation)
        model, base_ck = load_spatial_model(
            args.base_ckpt, device, expected_sim_hash=sim_hash_val, for_training=True
        )
        assert model.critic_arch == "separate_gru" and model.vf_loss == "bce"
        pol_eval = SpatialDFAGruPolicy(
            model.obs_dim, model.num_types, model.hidden, model.gru_dim, model.ptr_dim, model.spatial_feat_dim,
            critic_arch=model.critic_arch, vf_loss=model.vf_loss,
        ).to(device, dtype=amp_dtype).eval()
        _sync_bf16_copy(model, pol_eval, flatten=True)
        s2r_mask = build_sim2real_obs_mask(V4_OBS_DIM, device, amp_dtype)

        def _load_opp(path_str: str):
            m, ck = load_spatial_model(path_str, device, expected_sim_hash=sim_hash_val)
            m = m.to(device=device, dtype=amp_dtype).eval()
            if use_cuda:
                m.gru.flatten_parameters()
            s2r = build_sim2real_obs_mask(V4_OBS_DIM, device, amp_dtype) if bool(ck.get("sim2real", False)) else None
            return m, s2r

        m_mac, s_mac = _load_opp(args.macro_v1_ckpt)
        m_exp, s_exp = _load_opp(args.exploiter_ckpt)

        tmp_env = btdb_env.VecOffsideEnv(args.data_dir, 1, args.frame_skip, args.max_ticks, 0, 0.0, False, [args.map_path], 0, True, False, 1)
        geom = tmp_env.map_spatial_geometry()[0]
        sp_table = torch.from_numpy(tmp_env.map_spatial_table()).to(device)
        sp_table_inf = sp_table.to(amp_dtype)
        cf_np, cxy_np = tmp_env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
        shared_role_prio = build_oracle_role_priority(args.map_path, args.data_dir, cxy_np[0], cf_np[0])
        oracle_coarse = _oracle_coarse_lists(args.map_path, args.data_dir, geom[0], geom[1])
        del tmp_env

        # Strictly disjoint training prefix of R20-R30 archive (tail 400 reserved for held-out Step 2C eval!)
        snaps_all, _ = load_fork_archive(
            args.lategame_archive, expected_sim_hash=sim_hash_val, min_round=20, max_round=30
        )
        train_lg_pool = snaps_all[:-400] if len(snaps_all) >= 600 else snaps_all
        print(f"[Step2B-CF] Fork archive R20-R30: total={len(snaps_all)}, train_prefix={len(train_lg_pool)} (tail 400 strictly held-out)", flush=True)

        # =====================================================================
        # PHASE 1: HARVEST HIGH-SIGNAL ROOTS ACROSS ALL 5 SKILLS
        # =====================================================================
        n_sk = int(args.roots_per_skill)
        half_n = n_sk // 2
        t_harv = time.perf_counter()

        roots_by_skill: Dict[str, List[SkillRoot]] = {
            "placement": [], "farming": [], "defense": [], "micro": [], "lategame": []
        }

        # Live harvesting vs v4_macro_v1
        h_mac = harvest_live_roots(
            pol_eval, s2r_mask, "v4_macro_v1", m_mac, s_mac, 0,
            quotas={"placement": half_n, "farming": half_n, "defense": half_n, "micro": half_n // 2},
            data_dir=args.data_dir, map_path=args.map_path, frame_skip=args.frame_skip, max_ticks=args.max_ticks,
            device=device, amp_dtype=amp_dtype, seed=args.seed + 11,
        )
        for k, v in h_mac.items():
            roots_by_skill[k].extend(v)

        # Live harvesting vs exploiter_vs_macro_v1
        h_exp = harvest_live_roots(
            pol_eval, s2r_mask, "exploiter_vs_macro_v1", m_exp, s_exp, 0,
            quotas={"placement": n_sk - len(roots_by_skill["placement"]), "defense": n_sk - len(roots_by_skill["defense"]), "micro": half_n // 2},
            data_dir=args.data_dir, map_path=args.map_path, frame_skip=args.frame_skip, max_ticks=args.max_ticks,
            device=device, amp_dtype=amp_dtype, seed=args.seed + 22,
        )
        for k, v in h_exp.items():
            roots_by_skill[k].extend(v)

        # Live harvesting vs Grandmaster (rich R2-R15 upgraded farming + R17-R28 micro)
        h_gm = harvest_live_roots(
            pol_eval, s2r_mask, "Grandmaster", None, None, 21,
            quotas={"farming": n_sk - len(roots_by_skill["farming"]), "micro": max(0, half_n - len(roots_by_skill["micro"]))},
            data_dir=args.data_dir, map_path=args.map_path, frame_skip=args.frame_skip, max_ticks=args.max_ticks,
            device=device, amp_dtype=amp_dtype, seed=args.seed + 33,
        )
        for k, v in h_gm.items():
            roots_by_skill[k].extend(v)

        # Archive harvesting for Micro (R20-R28 high-threat MOAB/BFB/ZOMG/Ceramic) + Late-Game (R20-R30)
        rem_micro = max(0, n_sk - len(roots_by_skill["micro"]))
        if rem_micro > 0:
            roots_by_skill["micro"].extend(harvest_archive_roots(
                pol_eval, s2r_mask, "v4_macro_v1", m_mac, s_mac, train_lg_pool,
                skill="micro", target_n=rem_micro, data_dir=args.data_dir, map_path=args.map_path,
                frame_skip=args.frame_skip, max_ticks=args.max_ticks, device=device, amp_dtype=amp_dtype, seed=args.seed + 44,
            ))

        roots_by_skill["lategame"].extend(harvest_archive_roots(
            pol_eval, s2r_mask, "v4_macro_v1", m_mac, s_mac, train_lg_pool,
            skill="lategame", target_n=half_n, data_dir=args.data_dir, map_path=args.map_path,
            frame_skip=args.frame_skip, max_ticks=args.max_ticks, device=device, amp_dtype=amp_dtype, seed=args.seed + 55,
        ))
        roots_by_skill["lategame"].extend(harvest_archive_roots(
            pol_eval, s2r_mask, "self_bc", pol_eval, s2r_mask, train_lg_pool,
            skill="lategame", target_n=n_sk - len(roots_by_skill["lategame"]), data_dir=args.data_dir, map_path=args.map_path,
            frame_skip=args.frame_skip, max_ticks=args.max_ticks, device=device, amp_dtype=amp_dtype, seed=args.seed + 66,
        ))

        print(
            f"[Step2B-CF] Harvested roots in {time.perf_counter()-t_harv:.1f}s: "
            + ", ".join(f"{k}={len(v)}" for k, v in roots_by_skill.items()),
            flush=True,
        )

        # =====================================================================
        # PHASE 2: RUN CRN PAIRED COUNTERFACTUAL ROLLOUTS PER SKILL
        # =====================================================================
        skill_cfg = {
            "placement": {"K": 16, "H": 60, "batch_B": 8, "life_tb": 0.05},
            "farming":   {"K": 6,  "H": 110, "batch_B": 16, "life_tb": 0.01},
            "defense":   {"K": 8,  "H": 60, "batch_B": 16, "life_tb": 0.02},
            "micro":     {"K": 6,  "H": 45, "batch_B": 16, "life_tb": 0.02},
            "lategame":  {"K": 8,  "H": 60, "batch_B": 16, "life_tb": 0.01},
        }
        opp_lookup: Dict[str, Tuple[Optional[SpatialDFAGruPolicy], Optional[torch.Tensor], int]] = {
            "v4_macro_v1": (m_mac, s_mac, 0),
            "exploiter_vs_macro_v1": (m_exp, s_exp, 0),
            "Grandmaster": (None, None, 21),
            "self_bc": (pol_eval, s2r_mask, 0),
        }

        dataset_by_skill: Dict[str, List[Dict[str, Any]]] = {k: [] for k in skill_cfg}
        cf_stats: Dict[str, Any] = {}

        for sk_idx, (sk, cfg) in enumerate(skill_cfg.items()):
            ts = time.perf_counter()
            # Group roots by opp_name so each Rayon batch shares one opponent configuration
            by_opp: Dict[str, List[SkillRoot]] = collections.defaultdict(list)
            for rt in roots_by_skill[sk]:
                by_opp[rt.opp_name].append(rt)

            b_step = cfg["batch_B"]
            for opp_nm, rlist in by_opp.items():
                om, os2r, bmode = opp_lookup[opp_nm]
                for off in range(0, len(rlist), b_step):
                    chunk = rlist[off : off + b_step]
                    recs = evaluate_counterfactual_batch(
                        chunk, sk, pol_eval, s2r_mask, om, os2r, bmode, oracle_coarse,
                        K=cfg["K"], R=args.crn_seeds, H=cfg["H"], c_visit=args.c_visit,
                        life_tiebreak=cfg["life_tb"], data_dir=args.data_dir, map_path=args.map_path,
                        frame_skip=args.frame_skip, max_ticks=args.max_ticks,
                        device=device, amp_dtype=amp_dtype, seed=args.seed + sk_idx * 10000 + off * 17,
                    )
                    dataset_by_skill[sk].extend(recs)

            recs_all = dataset_by_skill[sk]
            q_spreads = np.asarray([r["q_spread"] for r in recs_all], dtype=np.float64) if recs_all else np.zeros(1)
            beat_pct = 100.0 * float(np.mean([r["beat_base"] for r in recs_all])) if recs_all else 0.0
            v_cf_m = float(np.mean([r["v_cf"] for r in recs_all])) if recs_all else 0.0
            v_base_m = float(np.mean([r["v_base"] for r in recs_all])) if recs_all else 0.0
            top_promoted = collections.Counter(r["best_action_name"] for r in recs_all if r["beat_base"]).most_common(5)
            cf_stats[sk] = {
                "n_roots": int(len(recs_all)),
                "K": int(cfg["K"]),
                "R": int(args.crn_seeds),
                "H": int(cfg["H"]),
                "q_spread_mean": round(float(np.mean(q_spreads)), 4),
                "q_spread_median": round(float(np.median(q_spreads)), 4),
                "q_spread_p90": round(float(np.percentile(q_spreads, 90)), 4),
                "beat_base_pct": round(beat_pct, 2),
                "v_cf_mean": round(v_cf_m, 4),
                "v_base_mean": round(v_base_m, 4),
                "top_promoted_actions": top_promoted,
                "elapsed_s": round(time.perf_counter() - ts, 1),
            }
            print(
                f"[Step2B-CF] Skill={sk:9s} | n={len(recs_all):3d} (K={cfg['K']:2d},R={args.crn_seeds},H={cfg['H']:3d}) | "
                f"Q_spread mean={q_spreads.mean():.4f} med={np.median(q_spreads):.4f} p90={np.percentile(q_spreads,90):.4f} | "
                f"CF>Base={beat_pct:5.1f}% | V_cf={v_cf_m:.3f} vs V_base={v_base_m:.3f} | "
                f"top_promoted={top_promoted[:3]} ({cf_stats[sk]['elapsed_s']:.1f}s)",
                flush=True,
            )

        total_cf_roots = sum(len(v) for v in dataset_by_skill.values())
        print(f"[Step2B-CF] Total verified counterfactual roots across all 5 skills: {total_cf_roots}", flush=True)

        # =====================================================================
        # PHASE 3: 50% COUNTERFACTUAL + 50% ON-POLICY DAGGER DISTILLATION
        # =====================================================================
        # Build lightweight on-policy DAgger anti-forgetting pools (N = args.dagger_envs = 64)
        Nd = int(args.dagger_envs)
        nd_mac = max(2, int(round(Nd * 0.25)))
        nd_exp = max(2, int(round(Nd * 0.25)))
        nd_ch3 = max(2, int(round(Nd * 0.15)))
        nd_gm = max(2, int(round(Nd * 0.10)))
        nd_pf = max(2, int(round(Nd * 0.10)))
        nd_mir = max(2, Nd - (nd_mac + nd_exp + nd_ch3 + nd_gm + nd_pf))
        Nd = nd_mac + nd_exp + nd_ch3 + nd_gm + nd_pf + nd_mir

        dagger_specs = [
            ("v4_macro_v1", "v4_neural", nd_mac, "outscale", 20, 0, args.macro_v1_ckpt),
            ("exploiter_v1", "v4_neural", nd_exp, "outscale", 20, 0, args.exploiter_ckpt),
            ("v4_champ_v3", "v4_neural", nd_ch3, "outscale", 20, 0, args.champ_v3_ckpt),
            ("Grandmaster", "bot", nd_gm, "endurance_gm", 30, 21, None),
            ("ProFarm", "bot", nd_pf, "endurance_gm", 30, 5, None),
            ("DFA_Mirror", "dfa_mirror", nd_mir, "endurance_mirror", 99, 0, None),
        ]
        d_pools: List[OpponentPool] = []
        d_slices: List[Tuple[int, int]] = []
        off_d = 0
        for idx, (nm, kind, cnt, tmode, tcr, bmode, ckp) in enumerate(dagger_specs):
            pool = OpponentPool(
                name=nm, kind=kind, n_envs=cnt,
                data_dir=args.data_dir, map_path=args.map_path,
                frame_skip=args.frame_skip, max_ticks=20000,
                seed=args.seed + 90000 + idx * 1009,
                device=device, amp_dtype=amp_dtype, sim_hash_val=sim_hash_val,
                teacher_mode=tmode, teacher_close_round=tcr,
                bot_mode=bmode, opp_ckpt_path=ckp,
                shared_role_prio=shared_role_prio,
            )
            d_pools.append(pool)
            d_slices.append((off_d, off_d + cnt))
            off_d += cnt

        Td = int(args.dagger_steps)
        bit_masks_64 = _make_bit_masks_64(device)
        d_h = pol_eval.init_hidden(Nd, device, dtype=amp_dtype)
        d_hc = pol_eval.init_critic_hidden(Nd, device, dtype=amp_dtype)
        assert d_hc is not None
        d_prev_done = np.zeros((Nd,), dtype=np.bool_)

        d_obs_act = torch.empty((Td, Nd, V4_OBS_DIM), dtype=amp_dtype, device=device)
        d_tmask = torch.empty((Td, Nd, SPATIAL_NUM_TYPES), dtype=torch.bool, device=device)
        d_cbits = torch.empty((Td, Nd, SPATIAL_WORDS), dtype=torch.int64, device=device)
        d_fbits = torch.empty((Td, Nd), dtype=torch.int64, device=device)
        d_mids = torch.empty((Td, Nd), dtype=torch.int64, device=device)
        d_et = torch.empty((Td, Nd), dtype=torch.int64, device=device)
        d_ec = torch.empty((Td, Nd), dtype=torch.int64, device=device)
        d_ef = torch.empty((Td, Nd), dtype=torch.int64, device=device)
        d_done_prev = np.zeros((Td, Nd), dtype=np.bool_)
        d_done_after = np.zeros((Td, Nd), dtype=np.bool_)
        d_win_after = np.zeros((Td, Nd), dtype=np.int32)
        d_rnd_at = np.zeros((Td, Nd), dtype=np.int32)
        d_obs_priv_u16 = np.empty((Td, Nd, V4_OBS_DIM), dtype=np.uint16)
        d_flat_src = np.empty(Td * Nd, dtype=np.int64)
        d_bs_arr = np.empty(Td, dtype=np.int64)
        d_isrc = np.empty(Nd, dtype=np.int64)
        d_idst = np.empty(Nd, dtype=np.int64)
        d_critic_buf = CriticEpisodeBuffer(Nd, max_labeled_segments=1024)
        d_h_init_roll = d_h.clone()

        def _collect_dagger_chunk(beta: float = 0.35) -> None:
            nonlocal d_prev_done, d_h_init_roll
            d_h_init_roll = d_h.detach().clone()
            hc_init_cpu = d_hc.squeeze(0).detach().float().cpu().numpy().astype(np.float16)
            _sync_bf16_copy(model, pol_eval)
            with torch.no_grad():
                k_inf = pol_eval.encode_coarse_table(sp_table_inf)
            for t in range(Td):
                d_done_prev[t] = d_prev_done
                st_at = np.empty((Nd,), dtype=np.int64)
                st_ac = np.empty((Nd,), dtype=np.int64)
                st_af = np.empty((Nd,), dtype=np.int64)
                for pool, (s0, s1) in zip(d_pools, d_slices):
                    o_u16 = pool.obs_p0_v4_u16()
                    d_obs_priv_u16[t, s0:s1] = o_u16
                    d_rnd_at[t, s0:s1] = np.rint(_bf16_u16_to_f32(o_u16[:, 0]) * 40.0).astype(np.int32)
                    et_p, ec_p, ef_p, cb_p, fb_p = pool.teacher_labels()
                    obs_priv_g = torch.from_numpy(o_u16).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
                    obs_act_g = apply_sim2real_obs_mask(obs_priv_g, s2r_mask)
                    tm_g = torch.from_numpy(pool.v4_tm0).to(device, non_blocking=True)
                    mi_g = torch.from_numpy(pool.mids).to(device, non_blocking=True)
                    with torch.no_grad():
                        at_s, ac_s, af_s, _, _, _, _, _, h_sl, _, _ = act_spatial_batch(
                            pol_eval, pool.env, 0, None, obs_act_g, tm_g, None, mi_g,
                            k_inf, d_h[:, s0:s1, :].contiguous(), bit_masks_64, greedy=False, amp_dtype=amp_dtype,
                        )
                        _, hc_sl = pol_eval.forward_critic_step(obs_priv_g, d_hc[:, s0:s1, :].contiguous())
                    d_h[:, s0:s1, :].copy_(h_sl)
                    d_hc[:, s0:s1, :].copy_(hc_sl)
                    d_obs_act[t, s0:s1].copy_(obs_act_g)
                    d_tmask[t, s0:s1].copy_(tm_g)
                    d_mids[t, s0:s1].copy_(mi_g)
                    d_et[t, s0:s1].copy_(torch.from_numpy(et_p).to(device, non_blocking=True))
                    d_ec[t, s0:s1].copy_(torch.from_numpy(ec_p).to(device, non_blocking=True))
                    d_ef[t, s0:s1].copy_(torch.from_numpy(ef_p).to(device, non_blocking=True))
                    d_cbits[t, s0:s1].copy_(torch.from_numpy(cb_p).to(device, non_blocking=True))
                    d_fbits[t, s0:s1].copy_(torch.from_numpy(fb_p).to(device, non_blocking=True))
                    use_t = np.random.rand(pool.n_envs) < beta
                    st_at[s0:s1] = np.where(use_t, et_p, at_s)
                    st_ac[s0:s1] = np.where(use_t, ec_p, ac_s)
                    st_af[s0:s1] = np.where(use_t, ef_p, af_s)
                nxt_d = np.zeros((Nd,), dtype=np.bool_)
                for pool, (s0, s1) in zip(d_pools, d_slices):
                    db, wi, _ = pool.step(st_at[s0:s1], st_ac[s0:s1], st_af[s0:s1], bit_masks_64)
                    nxt_d[s0:s1] = db
                    d_done_after[t, s0:s1] = db
                    d_win_after[t, s0:s1] = wi
                if nxt_d.any():
                    dg = torch.from_numpy(nxt_d).to(device)
                    d_h[:, dg, :] = 0.0
                    d_hc[:, dg, :] = 0.0
                d_prev_done = nxt_d
            d_critic_buf.push_rollout_chunk(d_obs_priv_u16, d_done_prev, d_done_after, d_win_after, d_rnd_at, hc_init_cpu)

        # Optimizers for gentle 50/50 CF + DAgger refinement
        actor_named = [(n, p) for n, p in model.named_parameters() if not _is_critic_param(n)]
        critic_named = [(n, p) for n, p in model.named_parameters() if _is_critic_param(n)]
        opt_actor = torch.optim.AdamW(_make_adamw_param_groups(actor_named, args.lr_start, 1e-4), fused=use_cuda)
        opt_critic = torch.optim.AdamW(_make_adamw_param_groups(critic_named, args.lr_start, 1e-4), fused=use_cuda)

        all_type_recs = (
            dataset_by_skill["farming"]
            + dataset_by_skill["defense"]
            + dataset_by_skill["micro"]
            + dataset_by_skill["lategame"]
        )
        all_place_recs = dataset_by_skill["placement"]
        all_cf_recs = all_type_recs + all_place_recs

        # Warm-fill 2 initial on-policy DAgger chunks
        _collect_dagger_chunk(beta=0.35)
        _collect_dagger_chunk(beta=0.35)

        t_dist = time.perf_counter()
        for upd in range(1, args.distill_updates + 1):
            lr_now = _cosine_lr(upd - 1, args.distill_updates, args.lr_start, args.lr_end)
            for pg in opt_actor.param_groups:
                pg["lr"] = lr_now
            for pg in opt_critic.param_groups:
                pg["lr"] = lr_now

            if upd > 1 and (upd - 1) % args.dagger_refresh_every == 0:
                _collect_dagger_chunk(beta=0.35)

            model.train()

            # ---- A. Balanced 5-Skill Counterfactual Batch ----
            n_pl_b = max(4, args.cf_batch_size // 5)
            n_tp_b = args.cf_batch_size - n_pl_b

            # Sample type-skill batch (balanced across farming/defense/micro/lategame)
            tp_batch: List[Dict[str, Any]] = []
            per_tp = max(1, n_tp_b // 4)
            for sk in ("farming", "defense", "micro", "lategame"):
                pool_sk = dataset_by_skill[sk]
                if pool_sk:
                    idxs = np.random.choice(len(pool_sk), size=per_tp, replace=(len(pool_sk) < per_tp))
                    tp_batch.extend([pool_sk[int(i)] for i in idxs])
            pl_idxs = np.random.choice(len(all_place_recs), size=n_pl_b, replace=(len(all_place_recs) < n_pl_b))
            pl_batch = [all_place_recs[int(i)] for i in pl_idxs]

            # 1) Counterfactual Type KL Loss (weighted by root Q_spread so high-signal roots drive improvement!)
            obs_tp = torch.stack([r["obs_act"] for r in tp_batch], dim=0).to(device, dtype=torch.float32)
            h_tp = torch.stack([r["h_init"] for r in tp_batch], dim=0).unsqueeze(0).to(device, dtype=torch.float32)
            tm_tp = torch.stack([r["type_mask"] for r in tp_batch], dim=0).to(device)
            pi_tp = torch.stack([r["pi_type_cf"] for r in tp_batch], dim=0).to(device, dtype=torch.float32)
            w_tp = torch.tensor([min(2.0, max(0.25, r["q_spread"] / 0.03)) for r in tp_batch], dtype=torch.float32, device=device)

            t_logits_tp, _, _ = model.forward_trunk_step_actor_only(obs_tp, h_tp)
            log_p_tp = F.log_softmax(t_logits_tp.float().masked_fill(~tm_tp, -1e9), dim=-1)
            pos_tp = pi_tp > 0.0
            log_pi_tp = torch.where(pos_tp, pi_tp.clamp_min(1e-8).log(), torch.zeros_like(pi_tp))
            kl_tp_vec = (torch.where(pos_tp, pi_tp, torch.zeros_like(pi_tp)) * (log_pi_tp - log_p_tp)).sum(dim=-1)
            loss_cf_kl = (kl_tp_vec * w_tp).sum() / w_tp.sum().clamp_min(1e-6)

            # 2) Counterfactual Placement Coarse KL Loss (KL(pi_coarse_cf || p_coarse), zero-floor, Q_spread-weighted)
            obs_pl = torch.stack([r["obs_act"] for r in pl_batch], dim=0).to(device, dtype=torch.float32)
            h_pl = torch.stack([r["h_init"] for r in pl_batch], dim=0).unsqueeze(0).to(device, dtype=torch.float32)
            sl_pl = torch.tensor([r["place_slot"] for r in pl_batch], dtype=torch.int64, device=device)
            cb_pl = torch.stack([r["coarse_bits"] for r in pl_batch], dim=0).to(device)
            pi_pl = torch.stack([r["pi_coarse_cf"] for r in pl_batch], dim=0).to(device, dtype=torch.float32)
            w_pl = torch.tensor([min(2.0, max(0.25, r["q_spread"] / 0.03)) for r in pl_batch], dtype=torch.float32, device=device)
            mids_pl = torch.zeros((len(pl_batch),), dtype=torch.int64, device=device)

            _, h_out_pl, _ = model.forward_trunk_step_actor_only(obs_pl, h_pl)
            k_tab_train = model.encode_coarse_table(sp_table)
            c_logits_pl = model.coarse_logits_for_placements(h_out_pl, sl_pl, mids_pl, k_tab_train)
            c_mask_pl = unpack_u64_bits_1200(cb_pl, bit_masks_64)
            log_p_pl = F.log_softmax(c_logits_pl.float().masked_fill(~c_mask_pl, -1e9), dim=-1)
            pos_pl = pi_pl > 0.0
            log_pi_pl = torch.where(pos_pl, pi_pl.clamp_min(1e-8).log(), torch.zeros_like(pi_pl))
            kl_pl_vec = (torch.where(pos_pl, pi_pl, torch.zeros_like(pi_pl)) * (log_pi_pl - log_p_pl)).sum(dim=-1)
            loss_cf_coarse = (kl_pl_vec * w_pl).sum() / w_pl.sum().clamp_min(1e-6)

            # ---- B. 50% On-Policy DAgger Anti-Forgetting Actor Batch ----
            mb_idx = np.random.choice(Nd, size=min(32, Nd), replace=False).astype(np.int64)
            n_seg, n_init, max_len = btdb_env.build_packed_gru_plan_into(
                d_done_prev, mb_idx, d_flat_src, d_bs_arr, d_isrc, d_idst
            )
            n_tok = Td * mb_idx.shape[0]
            f_idx = torch.from_numpy(d_flat_src[:n_tok]).to(device, non_blocking=True)
            bs_cpu = torch.from_numpy(d_bs_arr[:max_len].copy())
            h0_d = torch.zeros((1, n_seg, model.gru_dim), dtype=amp_dtype, device=device)
            if n_init > 0:
                h0_d[:, torch.from_numpy(d_idst[:n_init]).to(device)] = d_h_init_roll[
                    :, torch.from_numpy(d_isrc[:n_init]).to(device)
                ].to(amp_dtype)

            obs_dp = d_obs_act.view(-1, V4_OBS_DIM).index_select(0, f_idx)
            tm_dp = d_tmask.view(-1, SPATIAL_NUM_TYPES).index_select(0, f_idx)
            et_dp = d_et.view(-1).index_select(0, f_idx)
            ec_dp = d_ec.view(-1).index_select(0, f_idx)
            ef_dp = d_ef.view(-1).index_select(0, f_idx)
            cb_dp = d_cbits.view(-1, SPATIAL_WORDS).index_select(0, f_idx)
            fb_dp = d_fbits.view(-1).index_select(0, f_idx)
            mi_dp = d_mids.view(-1).index_select(0, f_idx)

            if use_cuda:
                tl_d, _, ho_d = model.forward_trunk_packed_bf16(obs_dp, bs_cpu, h0_d)
            else:
                tl_d, _, ho_d = model.forward_trunk_packed(obs_dp.float(), bs_cpu, h0_d.float())
            ce_d_tok = F.cross_entropy(tl_d.float().masked_fill(~tm_dp, -1e9), et_dp, reduction="none")
            w_d_tok = torch.where(et_dp > 0, torch.full_like(ce_d_tok, 3.0), torch.ones_like(ce_d_tok))
            w_d_tok = torch.where((et_dp >= 14) & (et_dp <= 42), torch.full_like(w_d_tok, 5.0), w_d_tok)
            loss_d_type = (ce_d_tok * w_d_tok).sum() / w_d_tok.sum().clamp_min(1.0)
            pm_d = (et_dp >= 1) & (et_dp <= 3) & (fb_dp != 0)
            p_idx_d = pm_d.nonzero(as_tuple=False).squeeze(-1)
            if p_idx_d.numel() > 0:
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                    k_tab_d = model.encode_coarse_table(sp_table)
                    cl_d = model.coarse_logits_for_placements(ho_d[p_idx_d], et_dp[p_idx_d] - 1, mi_dp[p_idx_d], k_tab_d)
                    fl_d = model.fine_logits_for_placements(ho_d[p_idx_d], et_dp[p_idx_d] - 1, mi_dp[p_idx_d], ec_dp[p_idx_d], k_tab_d)
                loss_d_coarse = F.cross_entropy(cl_d.float().masked_fill(~unpack_u64_bits_1200(cb_dp[p_idx_d], bit_masks_64), -1e9), ec_dp[p_idx_d])
                loss_d_fine = F.cross_entropy(fl_d.float().masked_fill(~unpack_u64_bits_64(fb_dp[p_idx_d], bit_masks_64), -1e9), ef_dp[p_idx_d])
            else:
                loss_d_coarse = torch.zeros((), device=device)
                loss_d_fine = torch.zeros((), device=device)

            loss_dagger_actor = loss_d_type + 0.6 * loss_d_coarse + 0.3 * loss_d_fine
            loss_cf_actor = loss_cf_kl + 0.5 * loss_cf_coarse
            loss_actor_total = 0.5 * loss_cf_actor + 0.5 * loss_dagger_actor

            opt_actor.zero_grad(set_to_none=True)
            loss_actor_total.backward()
            torch.nn.utils.clip_grad_norm_([p for _, p in actor_named], 1.0)
            opt_actor.step()

            # ---- C. Privileged Critic 50% CF + 50% MC DAgger BCE Update ----
            cf_comb = tp_batch + pl_batch
            obs_c_cf = torch.stack([r["obs_priv"] for r in cf_comb], dim=0).to(device, dtype=torch.float32)
            hc_c_cf = torch.stack([r["hc_init"] for r in cf_comb], dim=0).unsqueeze(0).to(device, dtype=torch.float32)
            v_tgt_cf = torch.tensor([r["v_cf"] for r in cf_comb], dtype=torch.float32, device=device)
            raw_v_cf, _ = model.forward_critic_step(obs_c_cf, hc_c_cf)
            loss_c_cf = F.binary_cross_entropy_with_logits(raw_v_cf.float(), v_tgt_cf)

            batch_dc = d_critic_buf.sample_batch(32, model.gru_dim, device, amp_dtype)
            if batch_dc is not None:
                obs_dc, bs_dc, hc0_dc, y_dc, _ = batch_dc
                if use_cuda:
                    raw_v_dc = model.forward_critic_packed_bf16(obs_dc, bs_dc, hc0_dc)
                else:
                    raw_v_dc = model.forward_critic_packed(obs_dc.float(), bs_dc, hc0_dc.float())
                loss_c_dc = F.binary_cross_entropy_with_logits(raw_v_dc.float(), y_dc)
                loss_c_total = 0.5 * loss_c_cf + 0.5 * loss_c_dc
            else:
                loss_c_dc = torch.zeros((), device=device)
                loss_c_total = loss_c_cf

            opt_critic.zero_grad(set_to_none=True)
            loss_c_total.backward()
            torch.nn.utils.clip_grad_norm_([p for _, p in critic_named], 1.0)
            opt_critic.step()

            if upd == 1 or upd % 10 == 0 or upd == args.distill_updates:
                print(
                    f"[Step2B-Distill] upd={upd:3d}/{args.distill_updates} lr={lr_now:.1e} | "
                    f"CF_KL={loss_cf_kl.item():.4f} CF_Coarse={loss_cf_coarse.item():.4f} | "
                    f"DAgger_Act={loss_dagger_actor.item():.4f} (t={loss_d_type.item():.3f} c={loss_d_coarse.item():.3f}) | "
                    f"V_cf={loss_c_cf.item():.4f} V_mc={loss_c_dc.item():.4f} ({time.perf_counter()-t_dist:.1f}s)",
                    flush=True,
                )

        # Save v4_skill_cf.pt
        out_ckpt = Path(args.out_ckpt)
        extra_meta = {
            "tag": "v4_skill_cf",
            "sim2real": True,
            "seed": int(args.seed),
            "base_ckpt": str(args.base_ckpt),
            "total_cf_roots": int(total_cf_roots),
            "cf_distill_updates": int(args.distill_updates),
        }
        save_spatial_checkpoint(
            str(out_ckpt), model, opt_actor, int(base_ck.get("update", 250)) + args.distill_updates,
            extra=extra_meta, optimizer_critic=opt_critic, sim_hash=sim_hash_val,
        )

        stats_report = {
            "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "sim_hash": sim_hash_val,
            "base_ckpt": str(args.base_ckpt),
            "out_ckpt": str(out_ckpt),
            "total_cf_roots": int(total_cf_roots),
            "crn_seeds": int(args.crn_seeds),
            "distill_updates": int(args.distill_updates),
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "skills": cf_stats,
        }
        stats_path = log_path.with_suffix(".json")
        stats_path.write_text(json.dumps(stats_report, indent=2), encoding="utf-8")
        print(f"[Step2B-CF] Saved {out_ckpt} and {stats_path} in {stats_report['elapsed_s']:.1f}s.", flush=True)
        return 0
    finally:
        sys.stdout = tee._stdout
        tee.close()


if __name__ == "__main__":
    raise SystemExit(main())
