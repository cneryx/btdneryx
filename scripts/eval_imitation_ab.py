"""
Offside DFA: V4 Weighted vs. Unweighted Single-Strategy Imitation A/B Evaluation
(`scripts/eval_imitation_ab.py`).

Evaluates 4 primary arms on 200 fresh unused matched seeds (91001..91200) x 2 seats = 400 games/opponent
(R1 Offside, frame_skip=6, max_ticks=20000, sim2real=True, separate sim/policy seeding, GRU reset per game)
against frozen `v4_macro_v1` (primary), `exploiter_vs_macro_v1`, and `exp_g3` (held-out):
  - Arm B (`B_projected_v4`): Projected V4 teacher (mode="outscale", close_round=20, wait1_only=True, oracle_ptr)
  - Arm W (`W_weighted`):     checkpoints_imitation_ab/v4_bc_weighted.pt (greedy=False, standalone)
  - Arm U (`U_unweighted`):   checkpoints_imitation_ab/v4_bc_unweighted.pt (greedy=False, standalone)
  - Arm C (`C_v4_skill_bc`):  checkpoints_step2_skills/v4_skill_bc.pt (greedy=False, standalone)

Also runs a secondary greedy diagnostic (`greedy=True`) of Arm W and Arm U against `v4_macro_v1`
on the exact same 200 seeds x 2 seats = 400 games each.

Outputs under `logs/imitation_ab/`:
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
from typing import Any, Dict, List, Optional, Sequence

os.environ.setdefault("RAYON_NUM_THREADS", str(max(1, (os.cpu_count() or 12) - 1)))

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import btdb_env
from rl.distill_dfa_skills_v4 import V5ToV4ActionMapper
from rl.train_spatial import (
    SPATIAL_NUM_TYPES,
    V4_OBS_DIM,
    SpatialDFAGruPolicy,
    _make_bit_masks_64,
    apply_sim2real_obs_mask,
    build_sim2real_obs_mask,
    load_spatial_model,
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
from scripts.eval_teacher_transfer import (
    EXPECTED_SIM_HASH,
    V4_ACTION_NAMES,
    V4_SEND_INDICES,
    _decode_own_towers,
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


def _new_tracker(arm: str, opponent: str, seed: int, seat: int, greedy: bool) -> Dict[str, Any]:
    return {
        "arm": arm,
        "opponent": opponent,
        "seed": int(seed),
        "seat": int(seat),
        "greedy": bool(greedy),
        "first_leak_round": None,
        "first_leak_tick": None,
        "total_steps": 0,
        "noop_steps": 0,
        "act_steps": 0,
        "exec_counts": Counter(),
        "max_farm_20_plus": 0,
        "max_farm_30_plus": 0,
        "max_farms_total": 0,
        "sends_count": 0,
        "places_count": 0,
        "upgrades_count": 0,
        "sells_count": 0,
    }


def _update_farm_peaks(tr: Dict[str, Any], obs_f32_row: np.ndarray) -> None:
    n_tot = 0
    n_20 = 0
    n_30 = 0
    for s in range(NUM_TOWER_SLOTS):
        b = OWN_TOWERS_START + s * TOWER_FEAT_DIM
        if obs_f32_row[b] > 0.5 and obs_f32_row[b + 2] > 0.5:  # Farm
            n_tot += 1
            p1 = int(round(float(obs_f32_row[b + 6]) * 4.0))
            if p1 >= 2:
                n_20 += 1
            if p1 >= 3:
                n_30 += 1
    if n_tot > tr["max_farms_total"]:
        tr["max_farms_total"] = n_tot
    if n_20 > tr["max_farm_20_plus"]:
        tr["max_farm_20_plus"] = n_20
    if n_30 > tr["max_farm_30_plus"]:
        tr["max_farm_30_plus"] = n_30


def _finalize_record(tr: Dict[str, Any], outcome_code: int, terminal_round: int) -> Dict[str, Any]:
    if outcome_code > 0:
        outcome, score = "W", 1.0
    elif outcome_code < 0:
        outcome, score = "L", 0.0
    else:
        outcome, score = "D", 0.5

    tot = max(int(tr["total_steps"]), 1)
    ec = tr["exec_counts"]
    return {
        "arm": tr["arm"],
        "opponent": tr["opponent"],
        "seed": tr["seed"],
        "seat": tr["seat"],
        "greedy": tr["greedy"],
        "outcome": outcome,
        "score": score,
        "terminal_round": int(terminal_round),
        "first_leak_round": tr["first_leak_round"],
        "first_leak_tick": tr["first_leak_tick"],
        "total_steps": int(tr["total_steps"]),
        "noop_steps": int(tr["noop_steps"]),
        "act_steps": int(tr["act_steps"]),
        "wait_rate": float(tr["noop_steps"]) / float(tot),
        "act_rate": float(tr["act_steps"]) / float(tot),
        "upg_farm_p1": int(ec.get("UpgFarmP1", 0)),
        "max_farms_total": int(tr["max_farms_total"]),
        "max_farm_20_plus": int(tr["max_farm_20_plus"]),
        "max_farm_30_plus": int(tr["max_farm_30_plus"]),
        "act_smfc": int(ec.get("ActSMFC", 0)),
        "act_gz": int(ec.get("ActGZ", 0)),
        "tower_boosts": int(ec.get("TowerBoost", 0)),
        "bloon_boosts": int(ec.get("BloonBoost", 0)),
        "places_count": int(tr["places_count"]),
        "upgrades_count": int(tr["upgrades_count"]),
        "sells_count": int(tr["sells_count"]),
        "sends_count": int(tr["sends_count"]),
        "action_counts": dict(ec),
    }


@torch.no_grad()
def run_matched_batch(
    arm_name: str,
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
    arm_model: Optional[SpatialDFAGruPolicy],
    arm_s2r: Optional[torch.Tensor],
    arm_greedy: bool,
    opp_model: SpatialDFAGruPolicy,
    opp_s2r: Optional[torch.Tensor],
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

    is_teacher = (arm_name == "B_projected_v4")
    ctrl = DFAReferenceController(role_prio, cf_map0, mode="outscale", close_round=20) if is_teacher else None
    mapper = V5ToV4ActionMapper(cell_w, cell_h, sub_w, sub_h, cxy_map0) if is_teacher else None

    sp_tab = torch.from_numpy(env.map_spatial_table()).to(device, dtype=amp_dtype)
    opp_k_table = opp_model.encode_coarse_table(sp_tab)
    arm_k_table = arm_model.encode_coarse_table(sp_tab) if arm_model is not None else None
    bit_masks_64 = _make_bit_masks_64(device)

    gen_opp = torch.Generator(device=device)
    gen_opp.manual_seed(_stable_seed_u64("policy_opp", seed_base, seat, opp_name))
    gen_arm = torch.Generator(device=device)
    gen_arm.manual_seed(_stable_seed_u64("policy_arm", seed_base, seat, arm_name, int(arm_greedy)))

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
    h_arm = arm_model.init_hidden(B, device, dtype=amp_dtype) if arm_model is not None else None

    arm_is_p0 = (seat == 0)
    arm_pi = 0 if arm_is_p0 else 1
    opp_pi = 1 - arm_pi

    finished = np.zeros(B, dtype=bool)
    trackers = [_new_tracker(arm_name, opp_name, seed_base + i, seat, arm_greedy) for i in range(B)]
    records: List[Optional[Dict[str, Any]]] = [None] * B

    v5_at = np.zeros((B,), dtype=np.int64)
    v5_a1 = np.zeros((B,), dtype=np.int64)
    max_steps = (max_ticks // frame_skip) + 16

    for _step in range(max_steps):
        if finished.all():
            break

        obs_arm_u16 = obs0 if arm_is_p0 else obs1
        obs_opp_u16 = obs1 if arm_is_p0 else obs0
        tm_arm_v5 = tm0 if arm_is_p0 else tm1
        pm_arm_v5 = pm0 if arm_is_p0 else pm1
        cb_arm_v5 = cand0 if arm_is_p0 else cand1

        o_arm_f32 = _bf16_u16_to_f32(obs_arm_u16)

        # ---- Opponent action (always frozen V4 neural, sim2real=True, greedy=False) ----
        o_opp_raw = torch.from_numpy(v5_obs_to_v4_obs(obs_opp_u16)).view(torch.bfloat16).to(
            device, dtype=amp_dtype, non_blocking=True
        )
        o_opp_act = apply_sim2real_obs_mask(o_opp_raw, opp_s2r) if opp_s2r is not None else o_opp_raw
        env.get_spatial_type_masks_into(opp_pi, v4_tm_opp)
        tm_opp_g = torch.from_numpy(v4_tm_opp).to(device, non_blocking=True)
        mi_g = torch.from_numpy(mids).to(device, non_blocking=True)
        at_opp, ac_opp, af_opp, h_opp = act_spatial_batch_seeded(
            opp_model, env, opp_pi, o_opp_act, tm_opp_g, mi_g, opp_k_table, h_opp,
            bit_masks_64, generator=gen_opp, greedy=False,
        )

        # ---- Arm action (always native V4 execution) ----
        if is_teacher:
            assert ctrl is not None and mapper is not None
            env.get_spatial_type_masks_into(arm_pi, v4_tm_arm)
            for i in range(B):
                if finished[i]:
                    v5_at[i] = v5_a1[i] = 0
                    continue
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
            at_arm, ac_arm, af_arm, _, _ = mapper.map_batch(
                env, v5_at, v5_a1, o_arm_f32, v4_tm_arm, player_idx=arm_pi
            )
        else:
            assert arm_model is not None and arm_k_table is not None and h_arm is not None
            o_arm_raw = torch.from_numpy(v5_obs_to_v4_obs(obs_arm_u16)).view(torch.bfloat16).to(
                device, dtype=amp_dtype, non_blocking=True
            )
            o_arm_act = apply_sim2real_obs_mask(o_arm_raw, arm_s2r) if arm_s2r is not None else o_arm_raw
            env.get_spatial_type_masks_into(arm_pi, v4_tm_arm)
            tm_arm_g = torch.from_numpy(v4_tm_arm).to(device, non_blocking=True)
            at_arm, ac_arm, af_arm, h_arm = act_spatial_batch_seeded(
                arm_model, env, arm_pi, o_arm_act, tm_arm_g, mi_g, arm_k_table, h_arm,
                bit_masks_64, generator=gen_arm, greedy=arm_greedy,
            )

        # Record pre-step action & board telemetry
        for i in range(B):
            if finished[i]:
                at_arm[i] = ac_arm[i] = af_arm[i] = 0
                continue
            tr = trackers[i]
            _update_farm_peaks(tr, o_arm_f32[i])
            e_t = int(at_arm[i])
            tr["total_steps"] += 1
            if e_t == 0:
                tr["noop_steps"] += 1
            else:
                tr["act_steps"] += 1
            tr["exec_counts"][V4_ACTION_NAMES[e_t]] += 1
            if 1 <= e_t <= 3:
                tr["places_count"] += 1
            elif 4 <= e_t <= 9:
                tr["upgrades_count"] += 1
            elif e_t in (10, 11, 43):
                tr["sells_count"] += 1
            elif e_t in V4_SEND_INDICES:
                tr["sends_count"] += 1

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
        obs_arm_post_u16 = obs0 if arm_is_p0 else obs1
        o_arm_post_f32 = _bf16_u16_to_f32(obs_arm_post_u16)

        for i in range(B):
            if finished[i]:
                continue
            tr = trackers[i]
            if not d_b[i]:
                if tr["first_leak_round"] is None and float(o_arm_post_f32[i, 9]) < 0.998:
                    summ = env.get_env_summary(i)
                    if summ["lives"][arm_pi] < 150:
                        tr["first_leak_round"] = int(summ["round"])
                        tr["first_leak_tick"] = int(summ["tick"])
            else:
                w = int(win[i])
                arm_w = w if arm_is_p0 else -w
                if arm_w < 0 and tr["first_leak_round"] is None:
                    tr["first_leak_round"] = int(rnd[i])
                    tr["first_leak_tick"] = int((_step + 1) * frame_skip)
                finished[i] = True
                records[i] = _finalize_record(tr, arm_w, int(rnd[i]))

        if d_b.any():
            dg = torch.from_numpy(d_b).to(device)
            h_opp[:, dg, :] = 0.0
            if h_arm is not None:
                h_arm[:, dg, :] = 0.0

    assert all(r is not None for r in records), "Some games did not finish within max_steps"
    return [r for r in records if r is not None]


def summarize_matchup(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(records)
    wins = sum(1 for r in records if r["outcome"] == "W")
    draws = sum(1 for r in records if r["outcome"] == "D")
    losses = sum(1 for r in records if r["outcome"] == "L")
    score_pct = 100.0 * sum(r["score"] for r in records) / max(n, 1)

    p0 = [r for r in records if r["seat"] == 0]
    p1 = [r for r in records if r["seat"] == 1]
    p0_pct = 100.0 * sum(r["score"] for r in p0) / max(len(p0), 1)
    p1_pct = 100.0 * sum(r["score"] for r in p1) / max(len(p1), 1)

    rounds = np.array([r["terminal_round"] for r in records], dtype=np.float64)
    leaks = [r["first_leak_round"] for r in records if r["first_leak_round"] is not None]

    tot_steps = sum(r["total_steps"] for r in records)
    tot_noop = sum(r["noop_steps"] for r in records)
    tot_act = sum(r["act_steps"] for r in records)
    wait_pct_pooled = 100.0 * tot_noop / max(tot_steps, 1)
    act_pct_pooled = 100.0 * tot_act / max(tot_steps, 1)

    return {
        "n": n,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "score_pct": round(score_pct, 2),
        "p0_score_pct": round(p0_pct, 2),
        "p1_score_pct": round(p1_pct, 2),
        "avg_terminal_round": round(float(np.mean(rounds)), 2),
        "med_terminal_round": round(float(np.median(rounds)), 1),
        "leak_rate_pct": round(100.0 * len(leaks) / max(n, 1), 1),
        "avg_first_leak_round": round(float(np.mean(leaks)), 2) if leaks else None,
        "avg_upg_farm_p1": round(float(np.mean([r["upg_farm_p1"] for r in records])), 2),
        "avg_max_farms": round(float(np.mean([r["max_farms_total"] for r in records])), 2),
        "avg_max_farm_20_plus": round(float(np.mean([r["max_farm_20_plus"] for r in records])), 2),
        "avg_max_farm_30_plus": round(float(np.mean([r["max_farm_30_plus"] for r in records])), 2),
        "avg_smfc": round(float(np.mean([r["act_smfc"] for r in records])), 2),
        "avg_gz": round(float(np.mean([r["act_gz"] for r in records])), 2),
        "avg_tb": round(float(np.mean([r["tower_boosts"] for r in records])), 2),
        "avg_bb": round(float(np.mean([r["bloon_boosts"] for r in records])), 2),
        "avg_places": round(float(np.mean([r["places_count"] for r in records])), 2),
        "avg_upgrades": round(float(np.mean([r["upgrades_count"] for r in records])), 2),
        "avg_sells": round(float(np.mean([r["sells_count"] for r in records])), 2),
        "avg_sends": round(float(np.mean([r["sends_count"] for r in records])), 2),
        "wait_rate_pct": round(wait_pct_pooled, 2),
        "act_rate_pct": round(act_pct_pooled, 2),
        "avg_steps_per_game": round(float(tot_steps) / max(n, 1), 1),
    }


def format_scorecard_md(report: Dict[str, Any]) -> str:
    prov = report["provenance"]
    arms = ["B_projected_v4", "W_weighted", "U_unweighted", "C_v4_skill_bc"]
    opps = ["v4_macro_v1", "exploiter_vs_macro_v1", "exp_g3"]

    lines = [
        "# Offside DFA: V4 Weighted vs. Unweighted Single-Strategy Imitation A/B Scorecard",
        "",
        "## Provenance",
        f"- **Timestamp (UTC):** `{prov['timestamp_utc']}`",
        f"- **Git Rev:** `{prov['git_rev']}`",
        f"- **SIM_PHYSICS_VERSION:** `{prov['sim_physics_version']}`",
        f"- **sim_hash:** `{prov['sim_hash']}`",
        f"- **Map:** `{prov['map_path']}` (R1 start, no archive starts, `frame_skip={prov['frame_skip']}`, `max_ticks={prov['max_ticks']}`, `sim2real=True`)",
        f"- **Fresh Matched Seeds:** `{prov['seed_start']}..{prov['seed_end']}` ({prov['n_seeds']} seeds x 2 seats = {prov['n_seeds']*2} games per cell)",
        "- **Held-out Opponent:** `exp_g3` (excluded from all training opponent pools)",
        "",
        "### Checkpoint SHA-256 Digests",
        "| Label | Path | SHA-256 |",
        "| :--- | :--- | :--- |",
    ]
    for lb, info in prov["checkpoints"].items():
        lines.append(f"| `{lb}` | `{info['path']}` | `{info['sha256']}` |")

    lines += [
        "",
        "## Main Scorecard (N = 400 per cell: 200 seeds x 2 seats, `greedy=False`, Zero Teacher Intervention)",
        "",
        "| Opponent | Arm | W / D / L | Score % | P0 % | P1 % | AvgR (MedR) | First Leak R | UpgFarmP1 | Max 2-0+ | Max 3-0+ | SMFC / GZ | TB / BB | Wait % / Act % |",
        "| :--- | :--- | :---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: | :---: | :---: | :---: |",
    ]
    for opp in opps:
        for arm in arms:
            s = report["summary"][opp][arm]
            fl = f"R{s['avg_first_leak_round']:.1f} ({s['leak_rate_pct']:.0f}%)" if s["avg_first_leak_round"] is not None else "None"
            lines.append(
                f"| `{opp}` | `{arm}` | {s['wins']}/{s['draws']}/{s['losses']} | **{s['score_pct']:.2f}%** | "
                f"{s['p0_score_pct']:.1f}% | {s['p1_score_pct']:.1f}% | "
                f"R{s['avg_terminal_round']:.1f} (R{s['med_terminal_round']:.0f}) | {fl} | "
                f"{s['avg_upg_farm_p1']:.2f} | {s['avg_max_farm_20_plus']:.2f} | {s['avg_max_farm_30_plus']:.2f} | "
                f"{s['avg_smfc']:.2f} / {s['avg_gz']:.2f} | {s['avg_tb']:.2f} / {s['avg_bb']:.2f} | "
                f"{s['wait_rate_pct']:.2f}% / {s['act_rate_pct']:.2f}% |"
            )

    lines += [
        "",
        "## Action Breakdown (Per Game Averages, `greedy=False`)",
        "",
        "| Opponent | Arm | Avg Steps | Wait % | Act % | Places | Upgrades | Sells | Sends |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for opp in opps:
        for arm in arms:
            s = report["summary"][opp][arm]
            lines.append(
                f"| `{opp}` | `{arm}` | {s['avg_steps_per_game']:.1f} | {s['wait_rate_pct']:.2f}% | "
                f"{s['act_rate_pct']:.2f}% | {s['avg_places']:.2f} | {s['avg_upgrades']:.2f} | "
                f"{s['avg_sells']:.2f} | {s['avg_sends']:.2f} |"
            )

    lines += [
        "",
        "## Paired Bootstrap Differences (5,000 Resamples by Seed, Both Seats Paired)",
        "",
        "| Opponent | Comparison | Mean Diff (pp) | 95% CI (pp) | Excludes 0? |",
        "| :--- | :--- | ---: | :---: | :---: |",
    ]
    for opp in opps:
        for pair_key in ("U_minus_W", "B_minus_U", "B_minus_W", "U_minus_C"):
            b = report["paired_bootstrap"][opp][pair_key]
            lines.append(
                f"| `{opp}` | `{pair_key}` | **{b['mean_diff_pp']:+.2f}** | "
                f"[{b['ci95_lo_pp']:+.2f}, {b['ci95_hi_pp']:+.2f}] | "
                f"{'YES' if b['excludes_zero'] else 'NO'} |"
            )

    # Secondary Greedy Diagnostic
    g_sum = report["greedy_diagnostic"]["summary"]
    g_boot = report["greedy_diagnostic"]["paired_bootstrap"]
    lines += [
        "",
        "## Secondary Diagnostic: Stochastic (`greedy=False`) vs Greedy (`greedy=True`) on `v4_macro_v1` (Seeds `91001..91200` x 2)",
        "",
        "| Arm | Mode | W / D / L | Score % | P0 % | P1 % | AvgR (MedR) | UpgFarmP1 | Max 2-0+ | Max 3-0+ | SMFC / GZ | TB / BB | Wait % / Act % |",
        "| :--- | :---: | :---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | :---: | :---: | :---: |",
    ]
    for lb, mode_s, s in [
        ("W_weighted", "greedy=False", report["summary"]["v4_macro_v1"]["W_weighted"]),
        ("W_weighted", "greedy=True", g_sum["W_weighted_greedy"]),
        ("U_unweighted", "greedy=False", report["summary"]["v4_macro_v1"]["U_unweighted"]),
        ("U_unweighted", "greedy=True", g_sum["U_unweighted_greedy"]),
    ]:
        lines.append(
            f"| `{lb}` | `{mode_s}` | {s['wins']}/{s['draws']}/{s['losses']} | **{s['score_pct']:.2f}%** | "
            f"{s['p0_score_pct']:.1f}% | {s['p1_score_pct']:.1f}% | "
            f"R{s['avg_terminal_round']:.1f} (R{s['med_terminal_round']:.0f}) | "
            f"{s['avg_upg_farm_p1']:.2f} | {s['avg_max_farm_20_plus']:.2f} | {s['avg_max_farm_30_plus']:.2f} | "
            f"{s['avg_smfc']:.2f} / {s['avg_gz']:.2f} | {s['avg_tb']:.2f} / {s['avg_bb']:.2f} | "
            f"{s['wait_rate_pct']:.2f}% / {s['act_rate_pct']:.2f}% |"
        )

    lines += [
        "",
        "| Comparison (`v4_macro_v1`) | Mean Diff (pp) | 95% CI (pp) | Excludes 0? |",
        "| :--- | ---: | :---: | :---: |",
    ]
    for pk in ("W_greedy_minus_stoch", "U_greedy_minus_stoch", "U_greedy_minus_W_greedy"):
        b = g_boot[pk]
        lines.append(
            f"| `{pk}` | **{b['mean_diff_pp']:+.2f}** | "
            f"[{b['ci95_lo_pp']:+.2f}, {b['ci95_hi_pp']:+.2f}] | "
            f"{'YES' if b['excludes_zero'] else 'NO'} |"
        )

    # Gap recovery summary
    rec = report["gap_recovery"]
    lines += [
        "",
        "## Gap Recovery Verdict (Primary: `v4_macro_v1`)",
        f"- **Fresh-seed Arm B (`B_projected_v4`):** `{rec['B_pct']:.2f}%`",
        f"- **Fresh-seed Arm C (`C_v4_skill_bc`):** `{rec['C_pct']:.2f}%` (fresh-seed `B - C` gap = `{rec['fresh_B_minus_C_pp']:+.2f} pp`; prior seeds `90001..90200` gap was `+67.75 pp`)",
        f"- **Arm W (`W_weighted`, single-strategy weighted):** `{rec['W_pct']:.2f}%` (recovers `{rec['W_recovery_of_fresh_gap_pct']:.1f}%` of fresh `B - C` gap)",
        f"- **Arm U (`U_unweighted`, single-strategy unweighted):** `{rec['U_pct']:.2f}%` (recovers `{rec['U_recovery_of_fresh_gap_pct']:.1f}%` of fresh `B - C` gap)",
        f"- **Unweighted vs Weighted lift (`U - W`):** `{rec['U_minus_W_pp']:+.2f} pp` (95% CI `[{rec['U_minus_W_ci'][0]:+.2f}, {rec['U_minus_W_ci'][1]:+.2f}]`)",
        f"- **Remaining gap (`B - best_student`):** `{rec['B_minus_best_pp']:+.2f} pp` (best student = `{rec['best_student']}`)",
    ]
    return "\n".join(lines) + "\n"


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Offside DFA: Weighted vs Unweighted Imitation A/B Evaluation")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--map-path", default="data/maps/offside.toml")
    p.add_argument("--seed-base", type=int, default=91001)
    p.add_argument("--n-seeds", type=int, default=200)
    p.add_argument("--frame-skip", type=int, default=6)
    p.add_argument("--max-ticks", type=int, default=20000)
    p.add_argument("--bootstrap-resamples", type=int, default=5000)
    p.add_argument("--w-ckpt", default="checkpoints_imitation_ab/v4_bc_weighted.pt")
    p.add_argument("--u-ckpt", default="checkpoints_imitation_ab/v4_bc_unweighted.pt")
    p.add_argument("--c-ckpt", default="checkpoints_step2_skills/v4_skill_bc.pt")
    p.add_argument("--out-dir", default="logs/imitation_ab")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    t0 = time.perf_counter()

    sim_hash_val = str(btdb_env.sim_hash(args.data_dir, [args.map_path]))
    assert sim_hash_val == EXPECTED_SIM_HASH, (
        f"sim_hash mismatch: got {sim_hash_val}, expected {EXPECTED_SIM_HASH}"
    )
    sim_phys_ver = str(getattr(btdb_env, "SIM_PHYSICS_VERSION", "unknown"))

    ckpt_paths = {
        "W_weighted": REPO_ROOT / args.w_ckpt,
        "U_unweighted": REPO_ROOT / args.u_ckpt,
        "C_v4_skill_bc": REPO_ROOT / args.c_ckpt,
        "v4_macro_v1": REPO_ROOT / "checkpoints_macro_v1/v4_macro_v1/spatial_latest.pt",
        "exploiter_vs_macro_v1": REPO_ROOT / "checkpoints_macro_v1/exploiter_vs_macro_v1/spatial_latest.pt",
        "exp_g3": REPO_ROOT / "checkpoints_psro/exp_g3/spatial_latest.pt",
    }
    ckpt_prov: Dict[str, Dict[str, str]] = {}
    for lb, pth in ckpt_paths.items():
        assert pth.exists(), f"Missing checkpoint: {pth}"
        ckpt_prov[lb] = {
            "path": str(pth.relative_to(REPO_ROOT)).replace("\\", "/"),
            "sha256": sha256_file(pth),
        }

    print(f"[ImitationAB] Verified sim_hash={sim_hash_val} ({sim_phys_ver})", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    s2r_mask = build_sim2real_obs_mask(V4_OBS_DIM, device, amp_dtype)

    probe_env = btdb_env.VecOffsideEnv(
        args.data_dir, 1, args.frame_skip, args.max_ticks, 0, 0.0, False, [args.map_path], 0, True, False, 1
    )
    cf_probe, cxy_probe = probe_env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
    role_prio = build_oracle_role_priority(args.map_path, args.data_dir, cxy_probe[0], cf_probe[0])
    del probe_env

    models: Dict[str, SpatialDFAGruPolicy] = {}
    for lb, pth in ckpt_paths.items():
        m, ck = load_spatial_model(str(pth), device, expected_sim_hash=sim_hash_val)
        assert bool(ck.get("sim2real", False)) is True, f"Checkpoint {lb} does not have sim2real=True"
        m = m.to(device=device, dtype=amp_dtype).eval()
        if device.type == "cuda":
            m.gru.flatten_parameters()
        models[lb] = m

    out_dir = REPO_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    games_jsonl_path = out_dir / "games.jsonl"

    arms = ["B_projected_v4", "W_weighted", "U_unweighted", "C_v4_skill_bc"]
    opps = ["v4_macro_v1", "exploiter_vs_macro_v1", "exp_g3"]

    all_records: Dict[str, Dict[str, List[Dict[str, Any]]]] = {opp: {arm: [] for arm in arms} for opp in opps}
    greedy_records: Dict[str, List[Dict[str, Any]]] = {"W_weighted_greedy": [], "U_unweighted_greedy": []}

    with open(games_jsonl_path, "w", encoding="utf-8") as fp_jsonl:
        for opp in opps:
            for arm in arms:
                arm_m = None if arm == "B_projected_v4" else models[arm]
                arm_s2r = None if arm == "B_projected_v4" else s2r_mask
                cell_t0 = time.perf_counter()
                for seat in (0, 1):
                    recs = run_matched_batch(
                        arm_name=arm,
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
                        arm_model=arm_m,
                        arm_s2r=arm_s2r,
                        arm_greedy=False,
                        opp_model=models[opp],
                        opp_s2r=s2r_mask,
                    )
                    all_records[opp][arm].extend(recs)
                    for r in recs:
                        fp_jsonl.write(json.dumps(r, separators=(",", ":")) + "\n")
                s = summarize_matchup(all_records[opp][arm])
                dt = time.perf_counter() - cell_t0
                print(
                    f"[ImitationAB] {arm:14s} vs {opp:21s} | "
                    f"W/D/L={s['wins']:3d}/{s['draws']:2d}/{s['losses']:3d} "
                    f"Score={s['score_pct']:6.2f}% (P0={s['p0_score_pct']:5.1f}%, P1={s['p1_score_pct']:5.1f}%) "
                    f"AvgR={s['avg_terminal_round']:4.1f} Wait={s['wait_rate_pct']:5.2f}% Act={s['act_rate_pct']:5.2f}% "
                    f"UpgFP1={s['avg_upg_farm_p1']:4.2f} ({dt:.1f}s)",
                    flush=True,
                )

        # Secondary greedy diagnostic on v4_macro_v1
        for g_key, base_arm in [("W_weighted_greedy", "W_weighted"), ("U_unweighted_greedy", "U_unweighted")]:
            cell_t0 = time.perf_counter()
            for seat in (0, 1):
                recs = run_matched_batch(
                    arm_name=g_key,
                    opp_name="v4_macro_v1",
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
                    arm_model=models[base_arm],
                    arm_s2r=s2r_mask,
                    arm_greedy=True,
                    opp_model=models["v4_macro_v1"],
                    opp_s2r=s2r_mask,
                )
                greedy_records[g_key].extend(recs)
                for r in recs:
                    fp_jsonl.write(json.dumps(r, separators=(",", ":")) + "\n")
            s = summarize_matchup(greedy_records[g_key])
            dt = time.perf_counter() - cell_t0
            print(
                f"[ImitationAB] {g_key:19s} vs {'v4_macro_v1':21s} | "
                f"W/D/L={s['wins']:3d}/{s['draws']:2d}/{s['losses']:3d} "
                f"Score={s['score_pct']:6.2f}% AvgR={s['avg_terminal_round']:4.1f} "
                f"Wait={s['wait_rate_pct']:5.2f}% Act={s['act_rate_pct']:5.2f}% ({dt:.1f}s)",
                flush=True,
            )

    summary: Dict[str, Dict[str, Any]] = {opp: {} for opp in opps}
    paired_boot: Dict[str, Dict[str, Any]] = {opp: {} for opp in opps}
    for opp in opps:
        for arm in arms:
            summary[opp][arm] = summarize_matchup(all_records[opp][arm])
        paired_boot[opp]["U_minus_W"] = paired_bootstrap_by_seed(
            all_records[opp]["U_unweighted"], all_records[opp]["W_weighted"],
            n_resamples=args.bootstrap_resamples, boot_seed=20260501,
        )
        paired_boot[opp]["B_minus_U"] = paired_bootstrap_by_seed(
            all_records[opp]["B_projected_v4"], all_records[opp]["U_unweighted"],
            n_resamples=args.bootstrap_resamples, boot_seed=20260502,
        )
        paired_boot[opp]["B_minus_W"] = paired_bootstrap_by_seed(
            all_records[opp]["B_projected_v4"], all_records[opp]["W_weighted"],
            n_resamples=args.bootstrap_resamples, boot_seed=20260503,
        )
        paired_boot[opp]["U_minus_C"] = paired_bootstrap_by_seed(
            all_records[opp]["U_unweighted"], all_records[opp]["C_v4_skill_bc"],
            n_resamples=args.bootstrap_resamples, boot_seed=20260504,
        )

    greedy_diag = {
        "summary": {
            "W_weighted_greedy": summarize_matchup(greedy_records["W_weighted_greedy"]),
            "U_unweighted_greedy": summarize_matchup(greedy_records["U_unweighted_greedy"]),
        },
        "paired_bootstrap": {
            "W_greedy_minus_stoch": paired_bootstrap_by_seed(
                greedy_records["W_weighted_greedy"], all_records["v4_macro_v1"]["W_weighted"],
                n_resamples=args.bootstrap_resamples, boot_seed=20260511,
            ),
            "U_greedy_minus_stoch": paired_bootstrap_by_seed(
                greedy_records["U_unweighted_greedy"], all_records["v4_macro_v1"]["U_unweighted"],
                n_resamples=args.bootstrap_resamples, boot_seed=20260512,
            ),
            "U_greedy_minus_W_greedy": paired_bootstrap_by_seed(
                greedy_records["U_unweighted_greedy"], greedy_records["W_weighted_greedy"],
                n_resamples=args.bootstrap_resamples, boot_seed=20260513,
            ),
        },
    }

    b_pct = summary["v4_macro_v1"]["B_projected_v4"]["score_pct"]
    w_pct = summary["v4_macro_v1"]["W_weighted"]["score_pct"]
    u_pct = summary["v4_macro_v1"]["U_unweighted"]["score_pct"]
    c_pct = summary["v4_macro_v1"]["C_v4_skill_bc"]["score_pct"]
    fresh_gap = max(b_pct - c_pct, 1e-6)
    best_st = "U_unweighted" if u_pct >= w_pct else "W_weighted"
    best_pct = max(u_pct, w_pct)
    uw_boot = paired_boot["v4_macro_v1"]["U_minus_W"]

    gap_recovery = {
        "B_pct": b_pct,
        "W_pct": w_pct,
        "U_pct": u_pct,
        "C_pct": c_pct,
        "fresh_B_minus_C_pp": round(b_pct - c_pct, 2),
        "W_recovery_of_fresh_gap_pct": round(100.0 * (w_pct - c_pct) / fresh_gap, 1),
        "U_recovery_of_fresh_gap_pct": round(100.0 * (u_pct - c_pct) / fresh_gap, 1),
        "U_minus_W_pp": uw_boot["mean_diff_pp"],
        "U_minus_W_ci": [uw_boot["ci95_lo_pp"], uw_boot["ci95_hi_pp"]],
        "best_student": best_st,
        "B_minus_best_pp": round(b_pct - best_pct, 2),
    }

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
        "greedy_diagnostic": greedy_diag,
        "gap_recovery": gap_recovery,
    }

    scorecard_json_path = out_dir / "scorecard.json"
    scorecard_md_path = out_dir / "scorecard.md"
    with open(scorecard_json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    md_text = format_scorecard_md(report)
    with open(scorecard_md_path, "w", encoding="utf-8") as f:
        f.write(md_text)

    print(f"[ImitationAB] Done in {elapsed_s:.1f}s -> {scorecard_md_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
