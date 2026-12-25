"""
Offside DFA: Experiment A — R20 Controller Crossover (`scripts/eval_r20_crossover.py`).

Isolates pre-R20 board construction from post-R20 execution with NO retraining:
  - Arm A: R1-19 Projected V4 Teacher  | R20+ Projected V4 Teacher
  - Arm B: R1-19 v4_bc_weighted (greedy) | R20+ v4_bc_weighted (greedy)
  - Arm C: R1-19 v4_bc_weighted (greedy) | R20+ Projected V4 Teacher
  - Arm D: R1-19 Projected V4 Teacher  | R20+ v4_bc_weighted (greedy)

Critical correctness invariants:
  - Maintains the student's GRU hidden state (`h_student`) continuously on EVERY step,
    including teacher-controlled steps, so switching at R20 gives the student warm history.
  - Switches controllers immediately before the first R20 decision (`cur_round >= 20`, once per game).
    Preserves all simulator state, cooldowns, incoming sends, and tower identities.
  - Evaluates 200 matched unused seeds (92001..92200) x 2 seats = 400 games per arm per opponent
    against frozen `v4_macro_v1` (PRIMARY), `exploiter_vs_macro_v1`, and `exp_g3`.

Outputs under `logs/r20_crossover/`:
  - `games.jsonl`
  - `scorecard.json`
  - `scorecard.md`
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import sys
import time
from collections import Counter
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
from rl.distill_dfa_skills_v4 import V5ToV4ActionMapper
from rl.train_spatial import (
    SPATIAL_NUM_TYPES,
    SPATIAL_WORDS,
    V4_OBS_DIM,
    SpatialDFAGruPolicy,
    _make_bit_masks_64,
    apply_sim2real_obs_mask,
    build_sim2real_obs_mask,
    load_spatial_model,
    u64_to_i64_view,
    unpack_u64_bits_64,
    unpack_u64_bits_1200,
)
from rl.train_v5 import (
    NUM_TOWER_SLOTS,
    OWN_TOWERS_START,
    TOWER_FEAT_DIM,
    V5_NUM_PTR_TYPES,
    V5_NUM_TYPES,
    V5_OBS_DIM,
    v5_obs_to_v4_obs,
    V5_ORACLE_K_DEFAULT,
)
from scripts.eval_step0_calibration import _act_spatial_stateless_vec
from scripts.eval_teacher_transfer import (
    EXPECTED_SIM_HASH,
    V4_ACTION_NAMES,
    _stable_seed_u64,
    act_spatial_batch_seeded,
    git_short_rev,
    paired_bootstrap_by_seed,
    sha256_file,
)
from scripts.test_dfa_feasibility import (
    DFAReferenceController,
    _bf16_u16_to_f32,
    build_oracle_role_priority,
)

TARGET_MODE_NAMES = ("First", "Last", "Close", "Strong")
ACT_BB = 17
ACT_FC_MOAB = 36
ACT_SMFC = 14
ACT_GZ = 15
ACT_TB = 16
ACT_SELL_DART = 11

ALL_CHECKPOINTS = {
    "v4_bc_weighted": "checkpoints_imitation_ab/v4_bc_weighted.pt",
    "v4_bc_unweighted": "checkpoints_imitation_ab/v4_bc_unweighted.pt",
    "v4_skill_bc": "checkpoints_step2_skills/v4_skill_bc.pt",
    "v4_macro_v1": "checkpoints_macro_v1/v4_macro_v1/spatial_latest.pt",
    "exploiter_vs_macro_v1": "checkpoints_macro_v1/exploiter_vs_macro_v1/spatial_latest.pt",
    "exp_g3": "checkpoints_psro/exp_g3/spatial_latest.pt",
}

ARMS = [
    ("A_T_to_T", "teacher", "teacher"),
    ("B_S_to_S", "student", "student"),
    ("C_S_to_T", "student", "teacher"),
    ("D_T_to_S", "teacher", "student"),
]
OPPS = ["v4_macro_v1", "exploiter_vs_macro_v1", "exp_g3"]


def _inspect_board(obs_f32_row: np.ndarray) -> Dict[str, Any]:
    """Decode own tower composition, Juggernaut/SMFC/GZ status from a single obs row."""
    dart_count = 0
    dart_tiers: Dict[str, int] = {}
    jugg_count = 0
    jugg_tiers: Dict[str, int] = {}
    jugg_targeting: Dict[str, int] = {}
    smfc_count = 0
    smfc_ready = False
    smfc_active = False
    farm_count = 0
    farm_tiers: Dict[str, int] = {}
    farm_20_plus = 0
    farm_30_plus = 0
    ace_count = 0
    ace_tiers: Dict[str, int] = {}
    gz_count = 0
    gz_ready = False

    for s in range(NUM_TOWER_SLOTS):
        b = OWN_TOWERS_START + s * TOWER_FEAT_DIM
        if obs_f32_row[b] <= 0.5:
            continue
        p1 = int(round(float(obs_f32_row[b + 6]) * 4.0))
        p2 = int(round(float(obs_f32_row[b + 7]) * 4.0))
        tkey = f"{p1}-{p2}"
        ab_ready = float(obs_f32_row[b + 8]) > 0.5

        if obs_f32_row[b + 1] > 0.5:  # Dart
            dart_count += 1
            dart_tiers[tkey] = dart_tiers.get(tkey, 0) + 1
            if p1 == 4:
                jugg_count += 1
                jugg_tiers[tkey] = jugg_tiers.get(tkey, 0) + 1
                tm_idx = int(round(float(obs_f32_row[b + 11]) * 3.0))
                tm_idx = max(0, min(3, tm_idx))
                tm_name = TARGET_MODE_NAMES[tm_idx]
                jugg_targeting[tm_name] = jugg_targeting.get(tm_name, 0) + 1
            if p2 == 4:
                smfc_count += 1
                if ab_ready:
                    smfc_ready = True
            if float(obs_f32_row[b + 9]) > 0.5:
                smfc_active = True
        elif obs_f32_row[b + 2] > 0.5:  # Farm
            farm_count += 1
            farm_tiers[tkey] = farm_tiers.get(tkey, 0) + 1
            if p1 >= 2:
                farm_20_plus += 1
            if p1 >= 3:
                farm_30_plus += 1
        elif obs_f32_row[b + 3] > 0.5:  # Ace
            ace_count += 1
            ace_tiers[tkey] = ace_tiers.get(tkey, 0) + 1
            if p2 == 4:
                gz_count += 1
                if ab_ready:
                    gz_ready = True

    return {
        "dart_count": dart_count,
        "dart_tiers": dart_tiers,
        "jugg_count": jugg_count,
        "jugg_tiers": jugg_tiers,
        "jugg_targeting": jugg_targeting,
        "smfc_count": smfc_count,
        "smfc_ready": smfc_ready,
        "smfc_active": smfc_active,
        "farm_count": farm_count,
        "farm_tiers": farm_tiers,
        "farm_20_plus": farm_20_plus,
        "farm_30_plus": farm_30_plus,
        "ace_count": ace_count,
        "ace_tiers": ace_tiers,
        "gz_count": gz_count,
        "gz_ready": gz_ready,
    }


def _approx_cash_from_obs(obs_f32_row: np.ndarray) -> float:
    return float(np.expm1(max(0.0, float(obs_f32_row[7])) * 12.0))


def _approx_eco_from_obs(obs_f32_row: np.ndarray) -> float:
    return float(max(0.0, float(obs_f32_row[8])) * 3000.0)


def _approx_lives_from_obs(obs_f32_row: np.ndarray) -> float:
    return float(max(0.0, float(obs_f32_row[9])) * 150.0)


def _new_tracker(arm: str, opponent: str, seed: int, seat: int) -> Dict[str, Any]:
    return {
        "arm": arm,
        "opponent": opponent,
        "seed": int(seed),
        "seat": int(seat),
        "reached_r20": False,
        "r20_switch_tick": None,
        "r20_entry": None,
        "total_steps": 0,
        "r20_steps": 0,
        "noop_steps": 0,
        "exec_counts": Counter(),
        # Juggernaut telemetry
        "jugg_max_count": 0,
        "jugg_tier_steps": Counter(),
        "jugg_targeting_steps": Counter(),
        "jugg_last_tiers": {},
        "jugg_last_targeting": {},
        # SMFC telemetry
        "smfc_max_count": 0,
        "smfc_ready_steps": 0,
        "smfc_first_ready_round": None,
        "smfc_act_count": 0,
        "smfc_act_rounds": [],
        "smfc_act_ticks": [],
        "smfc_sell_while_owned": 0,
        "smfc_sell_rebuy_count": 0,
        "smfc_sell_rebuy_intervals_s": [],
        "_smfc_pending_rebuy_tick": None,
        "_prev_smfc_count": 0,
        # BloonBoost & FC-MOAB telemetry (R20+)
        "bb_r20_legal_steps": 0,
        "bb_r20_cash_sum": 0.0,
        "bb_r20_prob_sum": 0.0,
        "bb_exec_count": 0,
        "bb_r20_exec_count": 0,
        "bb_first_round": None,
        "bb_first_tick": None,
        "fcmoab_r20_legal_steps": 0,
        "fcmoab_r20_cash_sum": 0.0,
        "fcmoab_r20_prob_sum": 0.0,
        "fcmoab_exec_count": 0,
        "fcmoab_r20_exec_count": 0,
        "fcmoab_first_round": None,
        "fcmoab_first_tick": None,
        # Last pre-death snapshot
        "last_pre_lives": 150.0,
        "last_pre_cash": 650.0,
        "last_pre_board": None,
        "last_pre_tb_left": 3,
        "last_pre_tb_active": False,
    }


def _finalize_record(
    tr: Dict[str, Any],
    outcome_code: int,
    terminal_round: int,
    terminal_tick: int,
) -> Dict[str, Any]:
    if outcome_code > 0:
        outcome, score = "W", 1.0
    elif outcome_code < 0:
        outcome, score = "L", 0.0
    else:
        outcome, score = "D", 0.5

    tot = max(int(tr["total_steps"]), 1)
    r20_steps = int(tr["r20_steps"])
    ec = tr["exec_counts"]

    fatal_leak = None
    if outcome == "L":
        pb = tr["last_pre_board"] or {}
        fatal_leak = {
            "death_round": int(terminal_round),
            "death_tick": int(terminal_tick),
            "lives_delta": round(float(tr["last_pre_lives"]), 1),
            "cash_at_death": round(float(tr["last_pre_cash"]), 1),
            "farms_at_death": int(pb.get("farm_count", 0)),
            "darts_at_death": int(pb.get("dart_count", 0)),
            "juggs_at_death": int(pb.get("jugg_count", 0)),
            "aces_at_death": int(pb.get("ace_count", 0)),
            "smfc_ready_at_death": bool(pb.get("smfc_ready", False)),
            "smfc_active_at_death": bool(pb.get("smfc_active", False)),
            "gz_ready_at_death": bool(pb.get("gz_ready", False)),
            "tb_left_at_death": int(tr["last_pre_tb_left"]),
            "tb_active_at_death": bool(tr["last_pre_tb_active"]),
        }

    return {
        "arm": tr["arm"],
        "opponent": tr["opponent"],
        "seed": tr["seed"],
        "seat": tr["seat"],
        "outcome": outcome,
        "score": score,
        "terminal_round": int(terminal_round),
        "terminal_tick": int(terminal_tick),
        "reached_r20": bool(tr["reached_r20"]),
        "r20_switch_tick": tr["r20_switch_tick"],
        "r20_entry": tr["r20_entry"],
        "total_steps": int(tr["total_steps"]),
        "r20_steps": r20_steps,
        "wait_rate": float(tr["noop_steps"]) / float(tot),
        "jugg_max_count": int(tr["jugg_max_count"]),
        "jugg_last_tiers": dict(tr["jugg_last_tiers"]),
        "jugg_last_targeting": dict(tr["jugg_last_targeting"]),
        "jugg_tier_steps": dict(tr["jugg_tier_steps"]),
        "jugg_targeting_steps": dict(tr["jugg_targeting_steps"]),
        "smfc_max_count": int(tr["smfc_max_count"]),
        "smfc_ready_steps": int(tr["smfc_ready_steps"]),
        "smfc_first_ready_round": tr["smfc_first_ready_round"],
        "smfc_act_count": int(tr["smfc_act_count"]),
        "smfc_act_rounds": list(tr["smfc_act_rounds"]),
        "smfc_act_ticks": list(tr["smfc_act_ticks"]),
        "smfc_sell_while_owned": int(tr["smfc_sell_while_owned"]),
        "smfc_sell_rebuy_count": int(tr["smfc_sell_rebuy_count"]),
        "smfc_sell_rebuy_intervals_s": [round(x, 2) for x in tr["smfc_sell_rebuy_intervals_s"]],
        "bb_r20_legal_steps": int(tr["bb_r20_legal_steps"]),
        "bb_r20_legal_rate": float(tr["bb_r20_legal_steps"]) / float(max(r20_steps, 1)) if tr["reached_r20"] else None,
        "bb_r20_mean_cash_when_legal": (float(tr["bb_r20_cash_sum"]) / float(tr["bb_r20_legal_steps"])) if tr["bb_r20_legal_steps"] > 0 else None,
        "bb_r20_mean_student_prob_when_legal": (float(tr["bb_r20_prob_sum"]) / float(tr["bb_r20_legal_steps"])) if tr["bb_r20_legal_steps"] > 0 else None,
        "bb_exec_count": int(tr["bb_exec_count"]),
        "bb_r20_exec_count": int(tr["bb_r20_exec_count"]),
        "bb_first_round": tr["bb_first_round"],
        "bb_first_tick": tr["bb_first_tick"],
        "fcmoab_r20_legal_steps": int(tr["fcmoab_r20_legal_steps"]),
        "fcmoab_r20_legal_rate": float(tr["fcmoab_r20_legal_steps"]) / float(max(r20_steps, 1)) if tr["reached_r20"] else None,
        "fcmoab_r20_mean_cash_when_legal": (float(tr["fcmoab_r20_cash_sum"]) / float(tr["fcmoab_r20_legal_steps"])) if tr["fcmoab_r20_legal_steps"] > 0 else None,
        "fcmoab_r20_mean_student_prob_when_legal": (float(tr["fcmoab_r20_prob_sum"]) / float(tr["fcmoab_r20_legal_steps"])) if tr["fcmoab_r20_legal_steps"] > 0 else None,
        "fcmoab_exec_count": int(tr["fcmoab_exec_count"]),
        "fcmoab_r20_exec_count": int(tr["fcmoab_r20_exec_count"]),
        "fcmoab_first_round": tr["fcmoab_first_round"],
        "fcmoab_first_tick": tr["fcmoab_first_tick"],
        "fatal_leak": fatal_leak,
        "action_counts": dict(ec),
    }


@torch.no_grad()
def _student_spatial_from_trunk(
    student_model: SpatialDFAGruPolicy,
    env: btdb_env.VecOffsideEnv,
    player_idx: int,
    t_logits: torch.Tensor,
    h_out: torch.Tensor,
    tmask_gpu: torch.Tensor,
    map_ids_gpu: torch.Tensor,
    k_table: torch.Tensor,
    bit_masks_64: torch.Tensor,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Greedy student action from precomputed trunk logits/h_out, plus masked softmax probs."""
    B = t_logits.shape[0]
    device = t_logits.device
    masked_l = t_logits.float().masked_fill(~tmask_gpu, -1e9)
    a_type = masked_l.argmax(dim=-1)
    probs = F.softmax(masked_l, dim=-1)
    at_np = a_type.cpu().numpy()
    probs_np = probs[:, [ACT_BB, ACT_FC_MOAB]].cpu().numpy()  # (B, 2)
    ac_np = np.zeros(B, dtype=np.int64)
    af_np = np.zeros(B, dtype=np.int64)

    local_idx_np = np.flatnonzero((at_np >= 1) & (at_np <= 3))
    if local_idx_np.size > 0:
        slots_np = at_np[local_idx_np] - 1
        place_idx = torch.from_numpy(local_idx_np).to(device, non_blocking=True)
        slots = torch.from_numpy(slots_np).to(device, non_blocking=True)
        mids = map_ids_gpu[place_idx]
        h_p = h_out[place_idx]

        c_bits_sel_np = np.empty((local_idx_np.size, SPATIAL_WORDS), dtype=np.int64)
        env.get_spatial_coarse_bits_into(player_idx, local_idx_np, slots_np, c_bits_sel_np)
        c_bits_sel = torch.from_numpy(c_bits_sel_np).to(device, non_blocking=True)
        c_mask = unpack_u64_bits_1200(c_bits_sel, bit_masks_64)

        c_logits = student_model.coarse_logits_for_placements(h_p, slots, mids, k_table)
        c_act = c_logits.float().masked_fill(~c_mask, -1e9).argmax(dim=-1)
        c_act_np = c_act.cpu().numpy()

        f_bits_u64 = env.get_spatial_fine_bits(player_idx, local_idx_np, slots_np, c_act_np)
        f_bits_gpu = torch.from_numpy(u64_to_i64_view(f_bits_u64)).to(device, non_blocking=True)
        f_mask = unpack_u64_bits_64(f_bits_gpu, bit_masks_64)

        f_logits = student_model.fine_logits_for_placements(h_p, slots, mids, c_act, k_table)
        f_act = f_logits.float().masked_fill(~f_mask, -1e9).argmax(dim=-1)
        f_act_np = f_act.cpu().numpy()

        ac_np[local_idx_np] = c_act_np
        af_np[local_idx_np] = f_act_np

    return at_np, ac_np, af_np, probs_np


@torch.no_grad()
def run_crossover_batch(
    arm_name: str,
    pre_ctrl: str,
    post_ctrl: str,
    opp_name: str,
    seat: int,
    seed_base: int,
    n_seeds: int,
    data_dir: str,
    map_path: str,
    frame_skip: int,
    max_ticks: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    role_prio: Dict[str, List[int]],
    student_model: SpatialDFAGruPolicy,
    s2r_mask: torch.Tensor,
    opp_model: SpatialDFAGruPolicy,
) -> List[Dict[str, Any]]:
    B = int(n_seeds)
    env = btdb_env.VecOffsideEnv(
        data_dir, B, frame_skip, max_ticks, 0, 0.0, False, [map_path], 0, True, False,
        int(seed_base) & 0xFFFFFFFFFFFFFFFF,
    )
    env.set_wait1_only(True)
    cf_np, cxy_np = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
    cf_map0 = cf_np[0].copy()
    cxy_map0 = cxy_np[0].copy()
    geom = env.map_spatial_geometry()[0]
    cell_w, cell_h, sub_w, sub_h = float(geom[0]), float(geom[1]), float(geom[2]), float(geom[3])

    uses_teacher = (pre_ctrl == "teacher") or (post_ctrl == "teacher")
    ctrl = DFAReferenceController(role_prio, cf_map0, mode="outscale", close_round=20) if uses_teacher else None
    mapper = V5ToV4ActionMapper(cell_w, cell_h, sub_w, sub_h, cxy_map0) if uses_teacher else None

    sp_tab = torch.from_numpy(env.map_spatial_table()).to(device, dtype=amp_dtype)
    opp_k_table = opp_model.encode_coarse_table(sp_tab)
    stu_k_table = student_model.encode_coarse_table(sp_tab)
    bit_masks_64 = _make_bit_masks_64(device)

    opp_seeds_i64 = torch.tensor(
        [int(_stable_seed_u64("policy_opp_r20x", seed_base + i, seat, opp_name)) & 0xFFFFFFFF for i in range(B)],
        dtype=torch.int64,
        device=device,
    )
    opp_temp_ones = torch.ones((B,), dtype=torch.float32, device=device)
    opp_arange_cache: Dict[Tuple[torch.device, int], torch.Tensor] = {}

    obs0 = np.empty((B, V5_OBS_DIM), dtype=np.uint16)
    tm0 = np.empty((B, V5_NUM_TYPES), dtype=np.bool_)
    pm0 = np.empty((B, V5_NUM_PTR_TYPES), dtype=np.uint32)
    obs1 = np.empty((B, V5_OBS_DIM), dtype=np.uint16)
    tm1 = np.empty((B, V5_NUM_TYPES), dtype=np.bool_)
    pm1 = np.empty((B, V5_NUM_PTR_TYPES), dtype=np.uint32)
    cand0 = np.empty((B, 3, 2), dtype=np.uint64)
    cand1 = np.empty((B, 3, 2), dtype=np.uint64)
    v4_tm_arm = np.empty((B, SPATIAL_NUM_TYPES), dtype=np.bool_)
    v4_tm_opp = np.empty((B, SPATIAL_NUM_TYPES), dtype=np.bool_)
    rew = np.empty((B,), dtype=np.float32)
    done = np.empty((B,), dtype=np.float32)
    rnd = np.empty((B,), dtype=np.int32)
    win = np.empty((B,), dtype=np.int32)
    aw0 = np.ones((B,), dtype=np.uint8)
    aw1 = np.ones((B,), dtype=np.uint8)
    mids = np.empty((B,), dtype=np.int64)

    env.reset_v5_into_bf16(
        obs0, tm0, pm0, place_mode="oracle_ptr", cand_bits_p0=cand0,
        obs_p1=obs1, type_mask_p1=tm1, ptr_mask_p1=pm1, cand_bits_p1=cand1, map_ids=mids,
    )

    h_opp = opp_model.init_hidden(B, device, dtype=amp_dtype)
    h_stu = student_model.init_hidden(B, device, dtype=amp_dtype)

    arm_is_p0 = (seat == 0)
    arm_pi = 0 if arm_is_p0 else 1
    opp_pi = 1 - arm_pi

    finished = np.zeros(B, dtype=bool)
    in_r20 = np.zeros(B, dtype=bool)
    trackers = [_new_tracker(arm_name, opp_name, seed_base + i, seat) for i in range(B)]
    records: List[Optional[Dict[str, Any]]] = [None] * B

    v5_at = np.zeros((B,), dtype=np.int64)
    v5_a1 = np.zeros((B,), dtype=np.int64)
    max_steps = (max_ticks // frame_skip) + 16
    ticks_per_s = 20.0

    for step in range(max_steps):
        if finished.all():
            break

        obs_arm_u16 = obs0 if arm_is_p0 else obs1
        obs_opp_u16 = obs1 if arm_is_p0 else obs0
        tm_arm_v5 = tm0 if arm_is_p0 else tm1
        pm_arm_v5 = pm0 if arm_is_p0 else pm1
        cb_arm_v5 = cand0 if arm_is_p0 else cand1

        o_arm_f32 = _bf16_u16_to_f32(obs_arm_u16)
        cur_rnd_arr = np.rint(o_arm_f32[:, 0] * 40.0).astype(np.int32)

        # ---- Check R20 transition IMMEDIATELY before decision ----
        for i in range(B):
            if finished[i] or in_r20[i]:
                continue
            if int(cur_rnd_arr[i]) >= 20:
                summ = env.get_env_summary(i)
                if int(summ["round"]) >= 20:
                    in_r20[i] = True
                    tr = trackers[i]
                    tr["reached_r20"] = True
                    tr["r20_switch_tick"] = int(summ["tick"])
                    bd = _inspect_board(o_arm_f32[i])
                    tr["r20_entry"] = {
                        "cash": round(float(summ["cash"][arm_pi]), 1),
                        "eco": round(float(summ["eco"][arm_pi]), 1),
                        "lives": int(summ["lives"][arm_pi]),
                        "dart_count": bd["dart_count"],
                        "dart_tiers": bd["dart_tiers"],
                        "jugg_count": bd["jugg_count"],
                        "smfc_count": bd["smfc_count"],
                        "farm_count": bd["farm_count"],
                        "farm_tiers": bd["farm_tiers"],
                        "farm_20_plus": bd["farm_20_plus"],
                        "farm_30_plus": bd["farm_30_plus"],
                        "ace_count": bd["ace_count"],
                        "ace_tiers": bd["ace_tiers"],
                        "gz_count": bd["gz_count"],
                    }

        # ---- Opponent action (always frozen V4 neural, sim2real=True, greedy=False) ----
        o_opp_raw = torch.from_numpy(v5_obs_to_v4_obs(obs_opp_u16)).view(torch.bfloat16).to(
            device, dtype=amp_dtype, non_blocking=True
        )
        o_opp_act = apply_sim2real_obs_mask(o_opp_raw, s2r_mask)
        env.get_spatial_type_masks_into(opp_pi, v4_tm_opp)
        tm_opp_g = torch.from_numpy(v4_tm_opp).to(device, non_blocking=True)
        mi_g = torch.from_numpy(mids).to(device, non_blocking=True)
        at_opp, ac_opp, af_opp, h_opp = _act_spatial_stateless_vec(
            opp_model, env, opp_pi, o_opp_act, tm_opp_g, mi_g, opp_k_table, h_opp,
            bit_masks_64, opp_seeds_i64, step, 1, 2, 3, opp_temp_ones, opp_temp_ones, opp_arange_cache,
        )

        # ---- ALWAYS update student's GRU hidden state on EVERY step ----
        o_arm_raw = torch.from_numpy(v5_obs_to_v4_obs(obs_arm_u16)).view(torch.bfloat16).to(
            device, dtype=amp_dtype, non_blocking=True
        )
        o_arm_act = apply_sim2real_obs_mask(o_arm_raw, s2r_mask)
        env.get_spatial_type_masks_into(arm_pi, v4_tm_arm)
        tm_arm_g = torch.from_numpy(v4_tm_arm).to(device, non_blocking=True)
        t_logits_stu, _, h_out_stu, h_stu = student_model.forward_trunk_step(o_arm_act, h_stu)

        # Student greedy action & BB/FC-MOAB probabilities
        need_stu_act = (pre_ctrl == "student") or (post_ctrl == "student")
        if need_stu_act:
            at_stu, ac_stu, af_stu, stu_probs_np = _student_spatial_from_trunk(
                student_model, env, arm_pi, t_logits_stu, h_out_stu, tm_arm_g, mi_g, stu_k_table, bit_masks_64
            )
        else:
            masked_l = t_logits_stu.float().masked_fill(~tm_arm_g, -1e9)
            stu_probs_np = F.softmax(masked_l, dim=-1)[:, [ACT_BB, ACT_FC_MOAB]].cpu().numpy()
            at_stu = ac_stu = af_stu = None

        # Teacher action if needed for any active env this step
        use_teacher_mask = np.where(in_r20, post_ctrl == "teacher", pre_ctrl == "teacher") & (~finished)
        at_tea = ac_tea = af_tea = None
        if use_teacher_mask.any():
            assert ctrl is not None and mapper is not None
            v5_at.fill(0)
            v5_a1.fill(0)
            tea_idxs = np.flatnonzero(use_teacher_mask)
            for i in tea_idxs:
                pm = pm_arm_v5[i].copy()
                pm[3:10] = 0
                has_20_dart = False
                sup_dart_slots: List[int] = []
                for s in range(NUM_TOWER_SLOTS):
                    b = OWN_TOWERS_START + s * TOWER_FEAT_DIM
                    if o_arm_f32[i, b] > 0.5 and o_arm_f32[i, b + 1] > 0.5:
                        p1 = int(round(float(o_arm_f32[i, b + 6]) * 4.0))
                        p2 = int(round(float(o_arm_f32[i, b + 7]) * 4.0))
                        if p1 == 2 and p2 < 3:
                            has_20_dart = True
                        elif p1 < 2 and p2 < 3:
                            sup_dart_slots.append(s)
                if has_20_dart and sup_dart_slots:
                    m0 = int(pm[0])
                    for s in sup_dart_slots:
                        m0 &= (~(1 << s) & 0xFFFFFFFF)
                    pm[0] = np.uint32(m0)
                a, x1, _ = ctrl.act_single(o_arm_f32[i], tm_arm_v5[i], pm, cb_arm_v5[i])
                v5_at[i], v5_a1[i] = a, x1
            at_tea, ac_tea, af_tea, _, _ = mapper.map_batch(
                env, v5_at, v5_a1, o_arm_f32, v4_tm_arm, player_idx=arm_pi
            )

        # Route actions per env according to in_r20
        at_arm = np.zeros(B, dtype=np.int64)
        ac_arm = np.zeros(B, dtype=np.int64)
        af_arm = np.zeros(B, dtype=np.int64)
        cur_tick = step * frame_skip

        for i in range(B):
            if finished[i]:
                continue
            if use_teacher_mask[i]:
                assert at_tea is not None and ac_tea is not None and af_tea is not None
                at_arm[i], ac_arm[i], af_arm[i] = at_tea[i], ac_tea[i], af_tea[i]
            else:
                assert at_stu is not None and ac_stu is not None and af_stu is not None
                at_arm[i], ac_arm[i], af_arm[i] = at_stu[i], ac_stu[i], af_stu[i]

            tr = trackers[i]
            bd = _inspect_board(o_arm_f32[i])
            r_now = int(cur_rnd_arr[i])
            cash_now = _approx_cash_from_obs(o_arm_f32[i])
            lives_now = _approx_lives_from_obs(o_arm_f32[i])
            tb_left = int(round(float(o_arm_f32[i, 10]) * 3.0))
            tb_active = float(o_arm_f32[i, 11]) > 0.5

            tr["last_pre_lives"] = lives_now
            tr["last_pre_cash"] = cash_now
            tr["last_pre_board"] = bd
            tr["last_pre_tb_left"] = tb_left
            tr["last_pre_tb_active"] = tb_active

            e_t = int(at_arm[i])
            tr["total_steps"] += 1
            if e_t == 0:
                tr["noop_steps"] += 1
            tr["exec_counts"][V4_ACTION_NAMES[e_t]] += 1

            # Juggernaut telemetry
            if bd["jugg_count"] > 0:
                if bd["jugg_count"] > tr["jugg_max_count"]:
                    tr["jugg_max_count"] = bd["jugg_count"]
                tr["jugg_last_tiers"] = bd["jugg_tiers"]
                tr["jugg_last_targeting"] = bd["jugg_targeting"]
                for tk, tv in bd["jugg_tiers"].items():
                    tr["jugg_tier_steps"][tk] += tv
                for tk, tv in bd["jugg_targeting"].items():
                    tr["jugg_targeting_steps"][tk] += tv

            # SMFC telemetry
            if bd["smfc_count"] > tr["smfc_max_count"]:
                tr["smfc_max_count"] = bd["smfc_count"]
            if bd["smfc_ready"]:
                tr["smfc_ready_steps"] += 1
                if tr["smfc_first_ready_round"] is None:
                    tr["smfc_first_ready_round"] = r_now
            if e_t == ACT_SMFC:
                tr["smfc_act_count"] += 1
                tr["smfc_act_rounds"].append(r_now)
                tr["smfc_act_ticks"].append(cur_tick)
            if e_t == ACT_SELL_DART and bd["smfc_count"] > 0:
                tr["smfc_sell_while_owned"] += 1
                if tr["_smfc_pending_rebuy_tick"] is None:
                    tr["_smfc_pending_rebuy_tick"] = cur_tick
            if tr["_smfc_pending_rebuy_tick"] is not None and bd["smfc_count"] > tr["_prev_smfc_count"]:
                tr["smfc_sell_rebuy_count"] += 1
                tr["smfc_sell_rebuy_intervals_s"].append((cur_tick - tr["_smfc_pending_rebuy_tick"]) / ticks_per_s)
                tr["_smfc_pending_rebuy_tick"] = None
            tr["_prev_smfc_count"] = bd["smfc_count"]

            # BloonBoost & FC-MOAB telemetry
            if e_t == ACT_BB:
                tr["bb_exec_count"] += 1
                if tr["bb_first_round"] is None:
                    tr["bb_first_round"] = r_now
                    tr["bb_first_tick"] = cur_tick
                if in_r20[i]:
                    tr["bb_r20_exec_count"] += 1
            if e_t == ACT_FC_MOAB:
                tr["fcmoab_exec_count"] += 1
                if tr["fcmoab_first_round"] is None:
                    tr["fcmoab_first_round"] = r_now
                    tr["fcmoab_first_tick"] = cur_tick
                if in_r20[i]:
                    tr["fcmoab_r20_exec_count"] += 1

            if in_r20[i]:
                tr["r20_steps"] += 1
                if v4_tm_arm[i, ACT_BB]:
                    tr["bb_r20_legal_steps"] += 1
                    tr["bb_r20_cash_sum"] += cash_now
                    tr["bb_r20_prob_sum"] += float(stu_probs_np[i, 0])
                if v4_tm_arm[i, ACT_FC_MOAB]:
                    tr["fcmoab_r20_legal_steps"] += 1
                    tr["fcmoab_r20_cash_sum"] += cash_now
                    tr["fcmoab_r20_prob_sum"] += float(stu_probs_np[i, 1])

        if arm_is_p0:
            at0_s, ac0_s, af0_s = at_arm, ac_arm, af_arm
            at1_s, ac1_s, af1_s = at_opp, ac_opp, af_opp
        else:
            at0_s, ac0_s, af0_s = at_opp, ac_opp, af_opp
            at1_s, ac1_s, af1_s = at_arm, ac_arm, af_arm

        env.step_mixed_v4_v5_into_bf16(
            False, False,
            at0_s, ac0_s, af0_s, at1_s, ac1_s, af1_s,
            obs0, tm0, pm0, obs1, tm1, pm1,
            rew, done, rnd, win, aw0, aw1,
            place_mode="oracle_ptr", cand_bits_p0=cand0, cand_bits_p1=cand1, map_ids=mids,
        )

        d_b = done > 0.5
        for i in range(B):
            if finished[i] or not d_b[i]:
                continue
            w = int(win[i])
            arm_w = w if arm_is_p0 else -w
            finished[i] = True
            records[i] = _finalize_record(trackers[i], arm_w, int(rnd[i]), (step + 1) * frame_skip)

        if d_b.any():
            dg = torch.from_numpy(d_b).to(device)
            h_opp[:, dg, :] = 0.0
            h_stu[:, dg, :] = 0.0

    assert all(r is not None for r in records), "Some games did not finish within max_steps"
    return [r for r in records if r is not None]


def summarize_arm(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(records)
    wins = sum(1 for r in records if r["outcome"] == "W")
    draws = sum(1 for r in records if r["outcome"] == "D")
    losses = sum(1 for r in records if r["outcome"] == "L")
    score_pct = 100.0 * sum(r["score"] for r in records) / max(n, 1)

    p0 = [r for r in records if r["seat"] == 0]
    p1 = [r for r in records if r["seat"] == 1]
    p0_pct = 100.0 * sum(r["score"] for r in p0) / max(len(p0), 1)
    p1_pct = 100.0 * sum(r["score"] for r in p1) / max(len(p1), 1)

    r20_recs = [r for r in records if r["reached_r20"]]
    r20_reach_pct = 100.0 * len(r20_recs) / max(n, 1)
    r20_cond_score_pct = (100.0 * sum(r["score"] for r in r20_recs) / len(r20_recs)) if r20_recs else None

    rounds = np.array([r["terminal_round"] for r in records], dtype=np.float64)

    # R20 entry state averages
    r20_entry_summary = None
    if r20_recs:
        es = [r["r20_entry"] for r in r20_recs if r["r20_entry"] is not None]
        dart_tiers: Counter = Counter()
        farm_tiers: Counter = Counter()
        ace_tiers: Counter = Counter()
        for e in es:
            for k, v in e["dart_tiers"].items():
                dart_tiers[k] += v
            for k, v in e["farm_tiers"].items():
                farm_tiers[k] += v
            for k, v in e["ace_tiers"].items():
                ace_tiers[k] += v
        ne = float(len(es))
        r20_entry_summary = {
            "n": len(es),
            "avg_cash": round(float(np.mean([e["cash"] for e in es])), 1),
            "avg_eco": round(float(np.mean([e["eco"] for e in es])), 1),
            "avg_lives": round(float(np.mean([e["lives"] for e in es])), 1),
            "net_worth": None,  # not directly exposed by VecOffsideEnv
            "avg_darts": round(float(np.mean([e["dart_count"] for e in es])), 2),
            "avg_juggs": round(float(np.mean([e["jugg_count"] for e in es])), 2),
            "avg_smfcs": round(float(np.mean([e["smfc_count"] for e in es])), 2),
            "avg_farms": round(float(np.mean([e["farm_count"] for e in es])), 2),
            "avg_farm_20_plus": round(float(np.mean([e["farm_20_plus"] for e in es])), 2),
            "avg_farm_30_plus": round(float(np.mean([e["farm_30_plus"] for e in es])), 2),
            "avg_aces": round(float(np.mean([e["ace_count"] for e in es])), 2),
            "avg_gzs": round(float(np.mean([e["gz_count"] for e in es])), 2),
            "dart_tiers_per_game": {k: round(v / ne, 2) for k, v in dart_tiers.most_common(6)},
            "farm_tiers_per_game": {k: round(v / ne, 2) for k, v in farm_tiers.most_common(6)},
            "ace_tiers_per_game": {k: round(v / ne, 2) for k, v in ace_tiers.most_common(4)},
        }

    # Juggernaut summary
    jugg_tier_tot: Counter = Counter()
    jugg_tgt_tot: Counter = Counter()
    for r in records:
        for k, v in r["jugg_tier_steps"].items():
            jugg_tier_tot[k] += v
        for k, v in r["jugg_targeting_steps"].items():
            jugg_tgt_tot[k] += v
    jt_sum = max(sum(jugg_tier_tot.values()), 1)
    jg_sum = max(sum(jugg_tgt_tot.values()), 1)
    jugg_summary = {
        "games_with_jugg_pct": round(100.0 * sum(1 for r in records if r["jugg_max_count"] > 0) / max(n, 1), 1),
        "avg_max_count": round(float(np.mean([r["jugg_max_count"] for r in records])), 2),
        "tier_share_pct": {k: round(100.0 * v / jt_sum, 1) for k, v in jugg_tier_tot.most_common()},
        "targeting_share_pct": {k: round(100.0 * v / jg_sum, 1) for k, v in jugg_tgt_tot.most_common()},
    }

    # SMFC summary
    all_rebuy_ivs = [iv for r in records for iv in r["smfc_sell_rebuy_intervals_s"]]
    smfc_first_ready_r = [r["smfc_first_ready_round"] for r in records if r["smfc_first_ready_round"] is not None]
    smfc_first_act_r = [r["smfc_act_rounds"][0] for r in records if r["smfc_act_rounds"]]
    smfc_summary = {
        "games_with_smfc_pct": round(100.0 * sum(1 for r in records if r["smfc_max_count"] > 0) / max(n, 1), 1),
        "games_smfc_ready_pct": round(100.0 * sum(1 for r in records if r["smfc_ready_steps"] > 0) / max(n, 1), 1),
        "avg_first_ready_round": round(float(np.mean(smfc_first_ready_r)), 2) if smfc_first_ready_r else None,
        "avg_act_count": round(float(np.mean([r["smfc_act_count"] for r in records])), 2),
        "avg_first_act_round": round(float(np.mean(smfc_first_act_r)), 2) if smfc_first_act_r else None,
        "avg_sell_while_owned": round(float(np.mean([r["smfc_sell_while_owned"] for r in records])), 2),
        "avg_sell_rebuy_count": round(float(np.mean([r["smfc_sell_rebuy_count"] for r in records])), 2),
        "avg_rebuy_interval_s": round(float(np.mean(all_rebuy_ivs)), 2) if all_rebuy_ivs else None,
    }

    # BloonBoost & FC-MOAB R20+ summary
    def _agg_r20_action(prefix: str) -> Dict[str, Any]:
        legal_rates = [r[f"{prefix}_r20_legal_rate"] for r in r20_recs if r[f"{prefix}_r20_legal_rate"] is not None]
        cash_vals = [r[f"{prefix}_r20_mean_cash_when_legal"] for r in r20_recs if r[f"{prefix}_r20_mean_cash_when_legal"] is not None]
        prob_vals = [r[f"{prefix}_r20_mean_student_prob_when_legal"] for r in r20_recs if r[f"{prefix}_r20_mean_student_prob_when_legal"] is not None]
        first_rs = [r[f"{prefix}_first_round"] for r in records if r[f"{prefix}_first_round"] is not None]
        first_ts = [r[f"{prefix}_first_tick"] for r in records if r[f"{prefix}_first_tick"] is not None]
        return {
            "r20_legality_rate_pct": round(100.0 * float(np.mean(legal_rates)), 2) if legal_rates else None,
            "r20_mean_cash_when_legal": round(float(np.mean(cash_vals)), 1) if cash_vals else None,
            "r20_mean_student_prob_when_legal": round(float(np.mean(prob_vals)), 4) if prob_vals else None,
            "avg_exec_count_all": round(float(np.mean([r[f"{prefix}_exec_count"] for r in records])), 2),
            "avg_exec_count_r20": round(float(np.mean([r[f"{prefix}_r20_exec_count"] for r in r20_recs])), 2) if r20_recs else None,
            "pct_games_executed": round(100.0 * sum(1 for r in records if r[f"{prefix}_exec_count"] > 0) / max(n, 1), 1),
            "avg_first_round": round(float(np.mean(first_rs)), 2) if first_rs else None,
            "avg_first_tick": round(float(np.mean(first_ts)), 1) if first_ts else None,
        }

    # Fatal leak summary
    fls = [r["fatal_leak"] for r in records if r["fatal_leak"] is not None]
    fatal_summary = None
    if fls:
        fatal_summary = {
            "n_losses": len(fls),
            "avg_death_round": round(float(np.mean([f["death_round"] for f in fls])), 2),
            "med_death_round": round(float(np.median([f["death_round"] for f in fls])), 1),
            "avg_lives_delta": round(float(np.mean([f["lives_delta"] for f in fls])), 1),
            "avg_cash_at_death": round(float(np.mean([f["cash_at_death"] for f in fls])), 1),
            "avg_farms_at_death": round(float(np.mean([f["farms_at_death"] for f in fls])), 2),
            "avg_darts_at_death": round(float(np.mean([f["darts_at_death"] for f in fls])), 2),
            "avg_juggs_at_death": round(float(np.mean([f["juggs_at_death"] for f in fls])), 2),
            "avg_aces_at_death": round(float(np.mean([f["aces_at_death"] for f in fls])), 2),
            "smfc_ready_pct_at_death": round(100.0 * sum(1 for f in fls if f["smfc_ready_at_death"]) / len(fls), 1),
            "smfc_active_pct_at_death": round(100.0 * sum(1 for f in fls if f["smfc_active_at_death"]) / len(fls), 1),
            "gz_ready_pct_at_death": round(100.0 * sum(1 for f in fls if f["gz_ready_at_death"]) / len(fls), 1),
            "avg_tb_left_at_death": round(float(np.mean([f["tb_left_at_death"] for f in fls])), 2),
            "tb_active_pct_at_death": round(100.0 * sum(1 for f in fls if f["tb_active_at_death"]) / len(fls), 1),
        }

    return {
        "n": n,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "score_pct": round(score_pct, 2),
        "p0_score_pct": round(p0_pct, 2),
        "p1_score_pct": round(p1_pct, 2),
        "r20_reach_pct": round(r20_reach_pct, 2),
        "r20_count": len(r20_recs),
        "r20_cond_score_pct": round(r20_cond_score_pct, 2) if r20_cond_score_pct is not None else None,
        "avg_terminal_round": round(float(np.mean(rounds)), 2),
        "med_terminal_round": round(float(np.median(rounds)), 1),
        "wait_rate_pct": round(100.0 * float(np.mean([r["wait_rate"] for r in records])), 2),
        "r20_entry": r20_entry_summary,
        "juggernaut": jugg_summary,
        "smfc": smfc_summary,
        "bloon_boost": _agg_r20_action("bb"),
        "fc_moab": _agg_r20_action("fcmoab"),
        "fatal_leak": fatal_summary,
    }


def _decision_verdict(primary_summary: Dict[str, Any]) -> Dict[str, Any]:
    s_a = primary_summary["A_T_to_T"]["score_pct"]
    s_b = primary_summary["B_S_to_S"]["score_pct"]
    s_c = primary_summary["C_S_to_T"]["score_pct"]
    s_d = primary_summary["D_T_to_S"]["score_pct"]
    gap_ab = max(s_a - s_b, 1e-6)
    c_rec = 100.0 * (s_c - s_b) / gap_ab
    d_rec = 100.0 * (s_d - s_b) / gap_ab

    # Clear threshold: approaches A if within 10pp of A or recovers >= 65% of A-B gap;
    # remains weak if recovers < 40% of A-B gap or > 20pp below A.
    c_close = (s_a - s_c <= 10.0) or (c_rec >= 65.0)
    d_close = (s_a - s_d <= 10.0) or (d_rec >= 65.0)
    c_weak = (s_a - s_c > 15.0) and (c_rec < 50.0)

    if c_close and not (d_close and s_d > s_c + 10.0):
        verdict = "C_APPROACHES_A"
        recommendation = "Prioritize R20 execution training (C recovers most of the A-B gap)."
    elif d_close and c_weak:
        verdict = "D_APPROACHES_A_C_WEAK"
        recommendation = "Prioritize opening & board construction (D recovers A while C remains weak)."
    elif c_close and d_close:
        verdict = "BOTH_APPROACH_A"
        recommendation = "Both stages contribute moderately; focus on whichever stage has the larger residual gap (compare A-C vs A-D)."
    elif c_rec >= d_rec + 15.0 and c_rec >= 40.0:
        verdict = "C_LEADING_PARTIAL"
        recommendation = "R20 execution is the larger lever (C > D), though pre-R20 state also contributes."
    elif d_rec >= c_rec + 15.0 and d_rec >= 40.0:
        verdict = "D_LEADING_PARTIAL"
        recommendation = "Opening & board construction is the larger lever (D > C), though R20 execution also contributes."
    else:
        verdict = "BOTH_REMAIN_WEAK"
        recommendation = "Investigate both stages & controller distribution shift (neither C nor D approaches A)."

    return {
        "verdict": verdict,
        "recommendation": recommendation,
        "A_pct": s_a,
        "B_pct": s_b,
        "C_pct": s_c,
        "D_pct": s_d,
        "A_minus_B_pp": round(s_a - s_b, 2),
        "C_recovery_of_AB_pct": round(c_rec, 1),
        "D_recovery_of_AB_pct": round(d_rec, 1),
    }


def format_scorecard_md(report: Dict[str, Any]) -> str:
    prov = report["provenance"]
    dv = report["decision_verdict"]
    lines = [
        "# Offside DFA: Experiment A — R20 Controller Crossover Scorecard",
        "",
        "## Provenance",
        f"- **Timestamp (UTC):** `{prov['timestamp_utc']}`",
        f"- **Git Rev:** `{prov['git_rev']}`",
        f"- **sim_hash:** `{prov['sim_hash']}`",
        f"- **Map:** `{prov['map_path']}` (R1 start, `frame_skip={prov['frame_skip']}`, `max_ticks={prov['max_ticks']}`, `sim2real=True`)",
        f"- **Seeds:** `{prov['seed_start']}..{prov['seed_end']}` ({prov['n_seeds']} seeds x 2 seats = {prov['n_seeds']*2} games per arm per opponent)",
        "- **Student checkpoint:** `v4_bc_weighted` (`greedy=True`, `sim2real=True`, GRU updated continuously on every step including teacher steps)",
        "- **Teacher:** Projected V4 Teacher (`mode=outscale, close_round=20, oracle_ptr, wait1_only=True, player_idx=seat`)",
        "- **Switch point:** Immediately before first decision with `round >= 20` (once per game)",
        "",
        "### Checkpoint SHA-256 Digests",
        "| Label | Path | SHA-256 |",
        "| :--- | :--- | :--- |",
    ]
    for lb, info in prov["checkpoints"].items():
        lines.append(f"| `{lb}` | `{info['path']}` | `{info['sha256']}` |")

    lines += [
        "",
        "## Main Crossover Table (N = 400 per cell)",
        "",
        "| Opponent | Arm (R1-19 -> R20+) | W / D / L | Score % | P0 % | P1 % | R20 Reach % | Cond R20+ Score % | AvgR (MedR) |",
        "| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for opp in OPPS:
        for arm_name, _, _ in ARMS:
            s = report["summary"][opp][arm_name]
            cr = f"{s['r20_cond_score_pct']:.2f}%" if s["r20_cond_score_pct"] is not None else "-"
            lines.append(
                f"| `{opp}` | `{arm_name}` | {s['wins']}/{s['draws']}/{s['losses']} | **{s['score_pct']:.2f}%** | "
                f"{s['p0_score_pct']:.1f}% | {s['p1_score_pct']:.1f}% | {s['r20_reach_pct']:.1f}% | {cr} | "
                f"R{s['avg_terminal_round']:.1f} (R{s['med_terminal_round']:.0f}) |"
            )

    lines += [
        "",
        "## Paired Bootstrap Differences (5,000 Resamples by Seed, Both Seats Paired)",
        "",
        "| Opponent | Comparison | Mean Diff (pp) | 95% CI (pp) | Excludes 0? |",
        "| :--- | :--- | ---: | :---: | :---: |",
    ]
    for opp in OPPS:
        for pk in ("A-B", "C-B", "D-B", "A-C", "A-D", "C-D"):
            b = report["paired_bootstrap"][opp][pk]
            lines.append(
                f"| `{opp}` | `{pk}` | **{b['mean_diff_pp']:+.2f}** | "
                f"[{b['ci95_lo_pp']:+.2f}, {b['ci95_hi_pp']:+.2f}] | "
                f"{'YES' if b['excludes_zero'] else 'NO'} |"
            )

    lines += [
        "",
        "## Decision Rule Verdict (Primary: `v4_macro_v1`)",
        f"- **Verdict:** `{dv['verdict']}`",
        f"- **Scores:** `A={dv['A_pct']:.2f}%`, `B={dv['B_pct']:.2f}%`, `C={dv['C_pct']:.2f}%` (recovers `{dv['C_recovery_of_AB_pct']:.1f}%` of `A-B`), `D={dv['D_pct']:.2f}%` (recovers `{dv['D_recovery_of_AB_pct']:.1f}%` of `A-B`)",
        f"- **Recommendation:** {dv['recommendation']}",
        "",
        "## R20 Entry State (Primary: `v4_macro_v1`, games reaching R20)",
        "",
        "| Arm | n | Cash | Eco | Lives | Darts (Juggs / SMFC) | Farms (2-0+ / 3-0+) | Aces (GZ) |",
        "| :--- | ---: | ---: | ---: | ---: | :---: | :---: | :---: |",
    ]
    for arm_name, _, _ in ARMS:
        e = report["summary"]["v4_macro_v1"][arm_name]["r20_entry"]
        if e is None:
            lines.append(f"| `{arm_name}` | 0 | - | - | - | - | - | - |")
        else:
            lines.append(
                f"| `{arm_name}` | {e['n']} | {e['avg_cash']:.0f} | {e['avg_eco']:.0f} | {e['avg_lives']:.1f} | "
                f"{e['avg_darts']:.2f} ({e['avg_juggs']:.2f} / {e['avg_smfcs']:.2f}) | "
                f"{e['avg_farms']:.2f} ({e['avg_farm_20_plus']:.2f} / {e['avg_farm_30_plus']:.2f}) | "
                f"{e['avg_aces']:.2f} ({e['avg_gzs']:.2f}) |"
            )

    lines += [
        "",
        "*(Note: exact `net_worth` is not directly exposed by `VecOffsideEnv.get_env_summary`.)*",
        "",
        "## Juggernaut & SMFC Telemetry (Primary: `v4_macro_v1`)",
        "",
        "| Arm | Jugg %g (max) | Jugg Tiers | Jugg Targeting | SMFC %g (ready %g) | First Ready R | SMFC Acts (1st R) | SMFC Sell / Rebuy (iv s) |",
        "| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: |",
    ]
    for arm_name, _, _ in ARMS:
        s = report["summary"]["v4_macro_v1"][arm_name]
        jg = s["juggernaut"]
        sm = s["smfc"]
        jt = ", ".join(f"{k}:{v:.0f}%" for k, v in list(jg["tier_share_pct"].items())[:3]) or "-"
        jtg = ", ".join(f"{k}:{v:.0f}%" for k, v in list(jg["targeting_share_pct"].items())[:3]) or "-"
        fr = f"R{sm['avg_first_ready_round']:.1f}" if sm["avg_first_ready_round"] is not None else "-"
        fa = f"R{sm['avg_first_act_round']:.1f}" if sm["avg_first_act_round"] is not None else "-"
        iv = f"{sm['avg_rebuy_interval_s']:.1f}s" if sm["avg_rebuy_interval_s"] is not None else "-"
        lines.append(
            f"| `{arm_name}` | {jg['games_with_jugg_pct']:.0f}% ({jg['avg_max_count']:.2f}) | {jt} | {jtg} | "
            f"{sm['games_with_smfc_pct']:.0f}% ({sm['games_smfc_ready_pct']:.0f}%) | {fr} | "
            f"{sm['avg_act_count']:.2f} ({fa}) | {sm['avg_sell_while_owned']:.2f} / {sm['avg_sell_rebuy_count']:.2f} ({iv}) |"
        )

    lines += [
        "",
        "## BloonBoost & FC-MOAB Telemetry at R20+ (Primary: `v4_macro_v1`)",
        "",
        "| Arm | Action | R20+ Legal % | Cash When Legal | Student Mean Prob | Exec/g (R20+) | % Games | 1st R (Tick) |",
        "| :--- | :--- | ---: | ---: | ---: | :---: | ---: | :---: |",
    ]
    for arm_name, _, _ in ARMS:
        s = report["summary"]["v4_macro_v1"][arm_name]
        for lb, d in [("BloonBoost", s["bloon_boost"]), ("FC-MOAB", s["fc_moab"])]:
            lr = f"{d['r20_legality_rate_pct']:.1f}%" if d["r20_legality_rate_pct"] is not None else "-"
            cs = f"{d['r20_mean_cash_when_legal']:.0f}" if d["r20_mean_cash_when_legal"] is not None else "-"
            pr = f"{d['r20_mean_student_prob_when_legal']:.4f}" if d["r20_mean_student_prob_when_legal"] is not None else "-"
            exr = f"{d['avg_exec_count_r20']:.2f}" if d["avg_exec_count_r20"] is not None else "-"
            f1 = f"R{d['avg_first_round']:.1f} ({d['avg_first_tick']:.0f})" if d["avg_first_round"] is not None else "-"
            lines.append(
                f"| `{arm_name}` | `{lb}` | {lr} | {cs} | {pr} | {d['avg_exec_count_all']:.2f} ({exr}) | {d['pct_games_executed']:.1f}% | {f1} |"
            )

    lines += [
        "",
        "## Fatal Leak Telemetry (Primary: `v4_macro_v1`, Losses Only)",
        "",
        "| Arm | nL | Avg Death R (Med) | Lives Delta | Cash | Farms | Darts (Juggs) | Aces (GZ rdy%) | SMFC rdy%/act% | TB left (act%) |",
        "| :--- | ---: | :---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: |",
    ]
    for arm_name, _, _ in ARMS:
        fl = report["summary"]["v4_macro_v1"][arm_name]["fatal_leak"]
        if fl is None:
            lines.append(f"| `{arm_name}` | 0 | - | - | - | - | - | - | - | - |")
        else:
            lines.append(
                f"| `{arm_name}` | {fl['n_losses']} | R{fl['avg_death_round']:.1f} (R{fl['med_death_round']:.0f}) | "
                f"{fl['avg_lives_delta']:.1f} | {fl['avg_cash_at_death']:.0f} | {fl['avg_farms_at_death']:.2f} | "
                f"{fl['avg_darts_at_death']:.2f} ({fl['avg_juggs_at_death']:.2f}) | "
                f"{fl['avg_aces_at_death']:.2f} ({fl['gz_ready_pct_at_death']:.0f}%) | "
                f"{fl['smfc_ready_pct_at_death']:.0f}% / {fl['smfc_active_pct_at_death']:.0f}% | "
                f"{fl['avg_tb_left_at_death']:.2f} ({fl['tb_active_pct_at_death']:.0f}%) |"
            )

    return "\n".join(lines) + "\n"


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Offside DFA: Experiment A — R20 Controller Crossover")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--map-path", default="data/maps/offside.toml")
    p.add_argument("--seed-base", type=int, default=92001)
    p.add_argument("--n-seeds", type=int, default=200)
    p.add_argument("--frame-skip", type=int, default=6)
    p.add_argument("--max-ticks", type=int, default=20000)
    p.add_argument("--bootstrap-resamples", type=int, default=5000)
    p.add_argument("--out-dir", default="logs/r20_crossover")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    t0 = time.perf_counter()

    sim_hash_val = str(btdb_env.sim_hash(args.data_dir, [args.map_path]))
    assert sim_hash_val == EXPECTED_SIM_HASH, (
        f"sim_hash mismatch: got {sim_hash_val}, expected {EXPECTED_SIM_HASH}"
    )
    sim_phys_ver = str(getattr(btdb_env, "SIM_PHYSICS_VERSION", "unknown"))

    ckpt_prov: Dict[str, Dict[str, str]] = {}
    for lb, rel in ALL_CHECKPOINTS.items():
        pth = REPO_ROOT / rel
        assert pth.exists(), f"Missing checkpoint: {pth}"
        ckpt_prov[lb] = {"path": rel, "sha256": sha256_file(pth)}

    print(f"[R20Crossover] Verified sim_hash={sim_hash_val} ({sim_phys_ver})", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    s2r_mask = build_sim2real_obs_mask(V4_OBS_DIM, device, amp_dtype)

    probe_env = btdb_env.VecOffsideEnv(
        args.data_dir, 1, args.frame_skip, args.max_ticks, 0, 0.0, False, [args.map_path], 0, True, False, 1
    )
    cf_probe, cxy_probe = probe_env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
    role_prio = build_oracle_role_priority(args.map_path, args.data_dir, cxy_probe[0], cf_probe[0])
    del probe_env

    # Load needed models (verify sim_hash & sim2real on all 6 checkpoints too)
    models: Dict[str, SpatialDFAGruPolicy] = {}
    for lb in ("v4_bc_weighted", "v4_macro_v1", "exploiter_vs_macro_v1", "exp_g3"):
        m, ck = load_spatial_model(str(REPO_ROOT / ALL_CHECKPOINTS[lb]), device, expected_sim_hash=sim_hash_val)
        assert bool(ck.get("sim2real", False)) is True, f"Checkpoint {lb} does not have sim2real=True"
        m = m.to(device=device, dtype=amp_dtype).eval()
        if device.type == "cuda":
            m.gru.flatten_parameters()
        models[lb] = m

    out_dir = REPO_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    games_jsonl = out_dir / "games.jsonl"

    all_records: Dict[str, Dict[str, List[Dict[str, Any]]]] = {
        opp: {arm_name: [] for arm_name, _, _ in ARMS} for opp in OPPS
    }

    with open(games_jsonl, "w", encoding="utf-8") as fp:
        for opp in OPPS:
            for arm_name, pre_c, post_c in ARMS:
                cell_t0 = time.perf_counter()
                for seat in (0, 1):
                    recs = run_crossover_batch(
                        arm_name=arm_name,
                        pre_ctrl=pre_c,
                        post_ctrl=post_c,
                        opp_name=opp,
                        seat=seat,
                        seed_base=args.seed_base,
                        n_seeds=args.n_seeds,
                        data_dir=args.data_dir,
                        map_path=args.map_path,
                        frame_skip=args.frame_skip,
                        max_ticks=args.max_ticks,
                        device=device,
                        amp_dtype=amp_dtype,
                        role_prio=role_prio,
                        student_model=models["v4_bc_weighted"],
                        s2r_mask=s2r_mask,
                        opp_model=models[opp],
                    )
                    all_records[opp][arm_name].extend(recs)
                    for r in recs:
                        fp.write(json.dumps(r, separators=(",", ":")) + "\n")
                s = summarize_arm(all_records[opp][arm_name])
                dt = time.perf_counter() - cell_t0
                cr = f"{s['r20_cond_score_pct']:.1f}%" if s["r20_cond_score_pct"] is not None else "-"
                print(
                    f"[R20Crossover] {arm_name:8s} vs {opp:21s} | "
                    f"W/D/L={s['wins']:3d}/{s['draws']:2d}/{s['losses']:3d} "
                    f"Score={s['score_pct']:6.2f}% (P0={s['p0_score_pct']:5.1f}%, P1={s['p1_score_pct']:5.1f}%) "
                    f"R20={s['r20_reach_pct']:5.1f}% CondR20={cr:>6s} AvgR={s['avg_terminal_round']:4.1f} ({dt:.1f}s)",
                    flush=True,
                )

    summary: Dict[str, Dict[str, Any]] = {opp: {} for opp in OPPS}
    paired_boot: Dict[str, Dict[str, Any]] = {opp: {} for opp in OPPS}
    pairs = [
        ("A-B", "A_T_to_T", "B_S_to_S", 20260601),
        ("C-B", "C_S_to_T", "B_S_to_S", 20260602),
        ("D-B", "D_T_to_S", "B_S_to_S", 20260603),
        ("A-C", "A_T_to_T", "C_S_to_T", 20260604),
        ("A-D", "A_T_to_T", "D_T_to_S", 20260605),
        ("C-D", "C_S_to_T", "D_T_to_S", 20260606),
    ]
    for opp in OPPS:
        for arm_name, _, _ in ARMS:
            summary[opp][arm_name] = summarize_arm(all_records[opp][arm_name])
        for pk, a1, a2, bseed in pairs:
            paired_boot[opp][pk] = paired_bootstrap_by_seed(
                all_records[opp][a1], all_records[opp][a2],
                n_resamples=args.bootstrap_resamples, boot_seed=bseed,
            )

    dv = _decision_verdict(summary["v4_macro_v1"])
    elapsed_s = time.perf_counter() - t0
    report = {
        "provenance": {
            "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "git_rev": git_short_rev(),
            "sim_physics_version": sim_phys_ver,
            "sim_hash": sim_hash_val,
            "map_path": args.map_path,
            "frame_skip": int(args.frame_skip),
            "max_ticks": int(args.max_ticks),
            "seed_start": int(args.seed_base),
            "seed_end": int(args.seed_base + args.n_seeds - 1),
            "n_seeds": int(args.n_seeds),
            "checkpoints": ckpt_prov,
            "elapsed_s": round(elapsed_s, 1),
        },
        "summary": summary,
        "paired_bootstrap": paired_boot,
        "decision_verdict": dv,
    }

    (out_dir / "scorecard.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / "scorecard.md").write_text(format_scorecard_md(report), encoding="utf-8")
    print(f"[R20Crossover] Done in {elapsed_s:.1f}s -> {out_dir / 'scorecard.md'}", flush=True)
    print(f"[R20Crossover] Verdict: {dv['verdict']} — {dv['recommendation']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
