"""
Offside DFA: Teacher Transfer Experiment (`scripts/eval_teacher_transfer.py`).

Evaluates 3 arms on Offside (`data/maps/offside.toml`, R1 start, no archive starts):
  - Arm A (`A_native_v5`):     DFAReferenceController(mode="outscale", close_round=20), oracle_ptr, wait1_only=True, native V5 execution.
  - Arm B (`B_projected_v4`):  Same observations & strategy as Arm A, with pm[3:10]=0 + support-Dart upgrade guard before act_single,
                               projected via V5ToV4ActionMapper.map_batch(..., player_idx=seat) and executed with the V4 decoder.
  - Arm C (`C_v4_skill_bc`):   Standalone v4_skill_bc student (greedy=False, sim2real=True, no teacher intervention).

Against 3 frozen V4 opponents (greedy=False, sim2real=True):
  1. `v4_macro_v1`           (PRIMARY comparison)
  2. `exploiter_vs_macro_v1`
  3. `exp_g3`

Matched 200 seeds (90001..90200) x 2 seats (seat=0, seat=1) = 3,600 games.
Runs explicit P1 asymmetric-board legality verification before launching the 3,600 games.
If both teachers (Arm A and Arm B) score < 50% vs `exp_g3`, automatically replays
`v4_macro_v1` vs `exp_g3` on the exact same 200 matched seeds x 2 seats (400 games).

Outputs under `logs/teacher_transfer/`:
  - `games.jsonl`
  - `scorecard.json`
  - `scorecard.md`
  - (optional) `macro_vs_exp_g3_games.jsonl`
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import subprocess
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
    SPATIAL_W,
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
from scripts.test_dfa_feasibility import (
    DFAReferenceController,
    _bf16_u16_to_f32,
    build_oracle_role_priority,
)

EXPECTED_SIM_HASH = "c582b611306ca3bf418d34dbd9ce485d7a9545d67c9a990f2fbcfbf752cf8228"

V4_ACTION_NAMES: List[str] = [
    "Noop",
    "PlaceDart",
    "PlaceFarm",
    "PlaceAce",
    "UpgDartP1",
    "UpgDartP2",
    "UpgFarmP1",
    "UpgFarmP2",
    "UpgAceP1",
    "UpgAceP2",
    "SellFarm",
    "SellDart",
    "CollectBank",
    "CycleAcePath",
    "ActSMFC",
    "ActGZ",
    "TowerBoost",
    "BloonBoost",
    "SendGroupedReds",
    "SendSpacedBlues",
    "SendGroupedBlues",
    "SendSpacedPinks",
    "SendGroupedGreens",
    "SendSpacedBlacks",
    "SendGroupedYellows",
    "SendSpacedWhites",
    "SendGroupedPinks",
    "SendSpacedLeads",
    "SendGroupedWhites",
    "SendGroupedBlacks",
    "SendCamoLeads",
    "SendGroupedZebras",
    "SendRegrowRainbows",
    "SendCamoRegrowRainbows",
    "SendFastCooldownCeramic",
    "SendMoab",
    "SendFastCooldownMoab",
    "SendBfb",
    "SendFastCooldownBfb",
    "SendZomg",
    "SendFastCooldownZomg",
    "PlaceSpikesSentExit",
    "PlaceSpikesAiExit",
    "SellAce",
    "ToggleDartTarget",
    "SendGroupedRainbows",
]
assert len(V4_ACTION_NAMES) == SPATIAL_NUM_TYPES
V4_SEND_INDICES = frozenset(i for i, nm in enumerate(V4_ACTION_NAMES) if nm.startswith("Send"))

V5_ACTION_NAMES: List[str] = list(btdb_env.V5_ACTION_NAMES)
assert len(V5_ACTION_NAMES) == V5_NUM_TYPES


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_short_rev() -> str:
    try:
        rev = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=str(REPO_ROOT), text=True
        ).strip()
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"], cwd=str(REPO_ROOT), text=True
        ).strip()
        return f"{rev}-dirty" if dirty else rev
    except Exception:
        return "unknown"


def _stable_seed_u64(*parts: Any) -> int:
    s = "|".join(str(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(s).digest()[:8], "little") & 0x7FFFFFFFFFFFFFFF


def _masked_sample_with_generator(
    logits: torch.Tensor,
    mask: torch.Tensor,
    generator: Optional[torch.Generator],
    greedy: bool = False,
) -> torch.Tensor:
    l = logits.float().masked_fill(~mask, -1e9)
    if greedy:
        return l.argmax(dim=-1)
    noise = torch.empty_like(l).exponential_(1.0, generator=generator).clamp_min_(1e-9)
    return (l - noise.log()).argmax(dim=-1)


@torch.no_grad()
def act_spatial_batch_seeded(
    model: SpatialDFAGruPolicy,
    env: btdb_env.VecOffsideEnv,
    player_idx: int,
    obs_gpu: torch.Tensor,
    tmask_gpu: torch.Tensor,
    map_ids_gpu: torch.Tensor,
    k_table: torch.Tensor,
    h: torch.Tensor,
    bit_masks_64: torch.Tensor,
    generator: Optional[torch.Generator],
    greedy: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, torch.Tensor]:
    """
    Batched V4 spatial policy inference with an explicit per-role `torch.Generator`
    (completely decoupled from simulator RNG and global torch RNG).
    """
    B = obs_gpu.shape[0]
    device = obs_gpu.device
    t_logits, _, h_out, h_new = model.forward_trunk_step(obs_gpu, h)

    a_type = _masked_sample_with_generator(t_logits, tmask_gpu, generator, greedy=greedy)
    at_np = a_type.cpu().numpy()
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

        c_logits = model.coarse_logits_for_placements(h_p, slots, mids, k_table)
        c_act = _masked_sample_with_generator(c_logits, c_mask, generator, greedy=greedy)
        c_act_np = c_act.cpu().numpy()

        f_bits_u64 = env.get_spatial_fine_bits(player_idx, local_idx_np, slots_np, c_act_np)
        f_bits_gpu = torch.from_numpy(u64_to_i64_view(f_bits_u64)).to(device, non_blocking=True)
        f_mask = unpack_u64_bits_64(f_bits_gpu, bit_masks_64)

        f_logits = model.fine_logits_for_placements(h_p, slots, mids, c_act, k_table)
        f_act = _masked_sample_with_generator(f_logits, f_mask, generator, greedy=greedy)
        f_act_np = f_act.cpu().numpy()

        ac_np[local_idx_np] = c_act_np
        af_np[local_idx_np] = f_act_np

    return at_np, ac_np, af_np, h_new


def verify_p1_asymmetric_legality(data_dir: str, map_path: str, frame_skip: int, max_ticks: int) -> Dict[str, Any]:
    """
    Explicitly verifies that `V5ToV4ActionMapper.map_batch(..., player_idx=1)` reads P1's
    actual coarse/fine placement masks (NOT P0's) on an asymmetric board and executes legally.
    """
    env = btdb_env.VecOffsideEnv(
        data_dir, 1, frame_skip, max_ticks, 0, 0.0, False, [map_path], 0, True, False, 77777
    )
    env.set_wait1_only(True)
    cf_np, cxy_np = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
    cxy_map0 = cxy_np[0].copy()
    geom = env.map_spatial_geometry()[0]
    mapper = V5ToV4ActionMapper(geom[0], geom[1], geom[2], geom[3], cxy_map0)

    obs0 = np.empty((1, V5_OBS_DIM), dtype=np.uint16)
    tm0 = np.empty((1, V5_NUM_TYPES), dtype=np.bool_)
    pm0 = np.empty((1, V5_NUM_PTR_TYPES), dtype=np.uint32)
    obs1 = np.empty((1, V5_OBS_DIM), dtype=np.uint16)
    tm1 = np.empty((1, V5_NUM_TYPES), dtype=np.bool_)
    pm1 = np.empty((1, V5_NUM_PTR_TYPES), dtype=np.uint32)
    cand0 = np.empty((1, 3, 2), dtype=np.uint64)
    cand1 = np.empty((1, 3, 2), dtype=np.uint64)
    v4_tm0 = np.empty((1, SPATIAL_NUM_TYPES), dtype=np.bool_)
    v4_tm1 = np.empty((1, SPATIAL_NUM_TYPES), dtype=np.bool_)
    rew = np.empty((1,), dtype=np.float32)
    done = np.empty((1,), dtype=np.float32)
    rnd = np.empty((1,), dtype=np.int32)
    win = np.empty((1,), dtype=np.int32)
    aw0 = np.ones((1,), dtype=np.uint8)
    aw1 = np.ones((1,), dtype=np.uint8)
    mids = np.empty((1,), dtype=np.int64)

    env.reset_v5_into_bf16(
        obs0, tm0, pm0, place_mode="oracle_ptr", cand_bits_p0=cand0,
        obs_p1=obs1, type_mask_p1=tm1, ptr_mask_p1=pm1, cand_bits_p1=cand1, map_ids=mids,
    )

    # Pick two well-separated legal Dart candidate spots (c_p0 != c_p1, > 60px apart)
    valid_darts = [idx for idx in range(128) if ((int(cand0[0, 0, idx >> 6]) >> (idx & 63)) & 1)]
    c_p0 = valid_darts[0]
    x0, y0 = float(cxy_map0[0, c_p0, 0]), float(cxy_map0[0, c_p0, 1])
    c_p1 = None
    for idx in valid_darts[1:]:
        xi, yi = float(cxy_map0[0, idx, 0]), float(cxy_map0[0, idx, 1])
        if (xi - x0) ** 2 + (yi - y0) ** 2 > 60.0 ** 2:
            c_p1 = idx
            break
    assert c_p1 is not None, "Could not find two separated Dart candidates on Offside"

    # Step 1: Place Dart at c_p0 for P0 (V5) and Dart at c_p1 for P1 (V5) -> asymmetric boards!
    env.step_mixed_v4_v5_into_bf16(
        True, True,
        np.array([3], dtype=np.int64), np.array([c_p0], dtype=np.int64), np.array([0], dtype=np.int64),
        np.array([3], dtype=np.int64), np.array([c_p1], dtype=np.int64), np.array([0], dtype=np.int64),
        obs0, tm0, pm0, obs1, tm1, pm1, rew, done, rnd, win, aw0, aw1,
        place_mode="oracle_ptr", cand_bits_p0=cand0, cand_bits_p1=cand1, map_ids=mids,
    )
    summ_after_1 = env.get_env_summary(0)
    assert summ_after_1["num_towers"] == [1, 1], f"Expected [1, 1] towers, got {summ_after_1['num_towers']}"

    # Verify raw coarse bitmasks actually differ between P0 and P1
    cb_p0 = np.empty((1, SPATIAL_WORDS), dtype=np.int64)
    cb_p1 = np.empty((1, SPATIAL_WORDS), dtype=np.int64)
    env.get_spatial_coarse_bits_into(0, np.array([0], dtype=np.int64), np.array([0], dtype=np.int64), cb_p0)
    env.get_spatial_coarse_bits_into(1, np.array([0], dtype=np.int64), np.array([0], dtype=np.int64), cb_p1)
    assert not np.array_equal(cb_p0, cb_p1), "P0 and P1 coarse masks should differ on asymmetric boards"

    env.get_spatial_type_masks_into(0, v4_tm0)
    env.get_spatial_type_masks_into(1, v4_tm1)
    o1_f32 = _bf16_u16_to_f32(obs1)

    # Case A: Ask mapper(player_idx=1) to place a Dart for P1 at c_p1 (OCCUPIED on P1, FREE on P0).
    # Buggy P0 lookup would return P0's fine bit at c_p1 which is ILLEGAL on P1!
    et_bug, ec_bug, ef_bug, _, _ = mapper.map_batch(
        env, np.array([3], dtype=np.int64), np.array([c_p1], dtype=np.int64), o1_f32, v4_tm1, player_idx=0
    )
    et_fix, ec_fix, ef_fix, cb_fix, fb_fix = mapper.map_batch(
        env, np.array([3], dtype=np.int64), np.array([c_p1], dtype=np.int64), o1_f32, v4_tm1, player_idx=1
    )
    # Check legality of buggy vs fixed against P1's true fine mask at chosen coarse cell
    fb_p1_for_bug = np.empty((1,), dtype=np.int64)
    env.get_spatial_fine_bits_into(1, np.array([0], dtype=np.int64), np.array([0], dtype=np.int64), ec_bug, fb_p1_for_bug)
    bug_legal_on_p1 = bool((int(np.uint64(fb_p1_for_bug[0])) >> int(ef_bug[0])) & 1)

    fb_p1_for_fix = np.empty((1,), dtype=np.int64)
    env.get_spatial_fine_bits_into(1, np.array([0], dtype=np.int64), np.array([0], dtype=np.int64), ec_fix, fb_p1_for_fix)
    fix_legal_on_p1 = bool((int(np.uint64(fb_p1_for_fix[0])) >> int(ef_fix[0])) & 1)
    assert et_fix[0] == 1 and fix_legal_on_p1, "Fixed player_idx=1 mapping must be strictly legal on P1"
    assert np.array_equal(cb_fix[0], cb_p1[0]), "Fixed player_idx=1 coarse mask must match P1's actual board"

    # Case B: Ask mapper(player_idx=1) to place a Dart for P1 at c_p0 (OCCUPIED on P0, FREE on P1),
    # and actually execute it via V4 decoder on P1 to confirm P1 tower count increments 1 -> 2!
    et_p1_at_c0, ec_p1_at_c0, ef_p1_at_c0, cb_p1_at_c0, fb_p1_at_c0 = mapper.map_batch(
        env, np.array([3], dtype=np.int64), np.array([c_p0], dtype=np.int64), o1_f32, v4_tm1, player_idx=1
    )
    assert et_p1_at_c0[0] == 1
    assert np.array_equal(cb_p1_at_c0[0], cb_p1[0])
    fb_check = np.empty((1,), dtype=np.int64)
    env.get_spatial_fine_bits_into(1, np.array([0], dtype=np.int64), np.array([0], dtype=np.int64), ec_p1_at_c0, fb_check)
    assert bool((int(np.uint64(fb_check[0])) >> int(ef_p1_at_c0[0])) & 1)

    # Execute P1's mapped V4 action (P0 does Noop) and verify P1 now has 2 towers!
    env.step_mixed_v4_v5_into_bf16(
        False, False,
        np.array([0], dtype=np.int64), np.array([0], dtype=np.int64), np.array([0], dtype=np.int64),
        et_p1_at_c0, ec_p1_at_c0, ef_p1_at_c0,
        obs0, tm0, pm0, obs1, tm1, pm1, rew, done, rnd, win, aw0, aw1,
        place_mode="oracle_ptr", cand_bits_p0=cand0, cand_bits_p1=cand1, map_ids=mids,
    )
    summ_after_2 = env.get_env_summary(0)
    assert summ_after_2["num_towers"] == [1, 2], f"Expected [1, 2] towers after P1 V4 placement, got {summ_after_2['num_towers']}"

    return {
        "passed": True,
        "c_p0_cand": int(c_p0),
        "c_p1_cand": int(c_p1),
        "asymmetric_coarse_masks_differ": True,
        "p0_lookup_at_p1_occupied_was_illegal_on_p1": (not bug_legal_on_p1),
        "p1_lookup_at_p1_occupied_is_legal_on_p1": fix_legal_on_p1,
        "p1_v4_exec_at_p0_occupied_towers_after": list(summ_after_2["num_towers"]),
    }


def _decode_own_towers(obs_f32_row: np.ndarray) -> List[Optional[Tuple[int, int, int, float, float]]]:
    """Returns 24-length list of None or (kind, p1, p2, x_px, y_px)."""
    out: List[Optional[Tuple[int, int, int, float, float]]] = [None] * NUM_TOWER_SLOTS
    for s in range(NUM_TOWER_SLOTS):
        b = OWN_TOWERS_START + s * TOWER_FEAT_DIM
        if obs_f32_row[b] <= 0.5:
            continue
        if obs_f32_row[b + 1] > 0.5:
            k = 0
        elif obs_f32_row[b + 2] > 0.5:
            k = 1
        elif obs_f32_row[b + 3] > 0.5:
            k = 2
        else:
            continue
        p1 = int(round(float(obs_f32_row[b + 6]) * 4.0))
        p2 = int(round(float(obs_f32_row[b + 7]) * 4.0))
        x = float(obs_f32_row[b + 4]) * 480.0
        y = float(obs_f32_row[b + 5]) * 640.0
        out[s] = (k, p1, p2, x, y)
    return out


def _cell_sub_to_xy(c: int, f: int, cell_w: float, cell_h: float, sub_w: float, sub_h: float) -> Tuple[float, float]:
    gx = float(c % SPATIAL_W)
    gy = float(c // SPATIAL_W)
    sx = float(f & 7)
    sy = float(f >> 3)
    return gx * cell_w + (sx + 0.5) * sub_w, gy * cell_h + (sy + 0.5) * sub_h


def _new_game_tracker(arm: str, opponent: str, seed: int, seat: int) -> Dict[str, Any]:
    return {
        "arm": arm,
        "opponent": opponent,
        "seed": int(seed),
        "seat": int(seat),
        "first_leak_round": None,
        "first_leak_tick": None,
        "req_counts": Counter(),
        "exec_counts": Counter(),
        "req_place_kinds": {"dart": 0, "farm": 0, "ace": 0},
        "exec_place_kinds": {"dart": 0, "farm": 0, "ace": 0},
        "placements": [],  # [round, slot, x, y]
        "req_targeting_changes": 0,
        "exec_targeting_changes": 0,
        "req_tb_rounds": [],
        "req_bb_rounds": [],
        "exec_tb_rounds": [],
        "exec_bb_rounds": [],
        "exec_sends_count": 0,
        "exec_r8_12_sends": 0,
        "mismatch_breakdown": {
            "placement_fallback": 0,
            "nonplace_fallback": 0,
            "upgrade_slot_mismatch": 0,
            "sell_slot_mismatch": 0,
            "placement_failed": 0,
            "placement_snapped": 0,
            "support_dart_guard_triggers": 0,
        },
        # Scratch for post-step Arm B board diff
        "_pending_b_check": None,
    }


def _finalize_game_record(tr: Dict[str, Any], outcome_code: int, terminal_round: int) -> Dict[str, Any]:
    if outcome_code > 0:
        outcome, score = "W", 1.0
    elif outcome_code < 0:
        outcome, score = "L", 0.0
    else:
        outcome, score = "D", 0.5

    mb = tr["mismatch_breakdown"]
    mismatch_total = (
        mb["placement_fallback"]
        + mb["nonplace_fallback"]
        + mb["upgrade_slot_mismatch"]
        + mb["sell_slot_mismatch"]
        + mb["placement_failed"]
    )
    rec: Dict[str, Any] = {
        "arm": tr["arm"],
        "opponent": tr["opponent"],
        "seed": tr["seed"],
        "seat": tr["seat"],
        "outcome": outcome,
        "score": score,
        "terminal_round": int(terminal_round),
        "first_leak_round": tr["first_leak_round"],
        "first_leak_tick": tr["first_leak_tick"],
        "requested_actions_summary": {
            "action_counts": dict(tr["req_counts"]),
            "tower_placements_by_kind": dict(tr["req_place_kinds"]),
            "targeting_changes": int(tr["req_targeting_changes"]),
            "tower_boost_rounds": tr["req_tb_rounds"],
            "bloon_boost_rounds": tr["req_bb_rounds"],
        },
        "executed_actions_summary": {
            "action_counts": dict(tr["exec_counts"]),
            "tower_placements_by_kind": dict(tr["exec_place_kinds"]),
            "placements": tr["placements"],
            "targeting_changes": int(tr["exec_targeting_changes"]),
            "tower_boost_rounds": tr["exec_tb_rounds"],
            "bloon_boost_rounds": tr["exec_bb_rounds"],
            "sends_count": int(tr["exec_sends_count"]),
            "r8_12_sends_count": int(tr["exec_r8_12_sends"]),
        },
    }
    if tr["arm"] == "B_projected_v4":
        rec["v5_to_v4_mismatch_count"] = int(mismatch_total)
        rec["v5_to_v4_mismatch_breakdown"] = dict(mb)
    return rec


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
    opp_model: SpatialDFAGruPolicy,
    opp_s2r: Optional[torch.Tensor],
) -> List[Dict[str, Any]]:
    """
    Runs `n_seeds` matched games in parallel on a freshly seeded `VecOffsideEnv(seed=seed_base)`
    for a single `(arm_name, opp_name, seat)` cell.
    """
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

    ctrl = DFAReferenceController(role_prio, cf_map0, mode="outscale", close_round=20) if arm_name in ("A_native_v5", "B_projected_v4") else None
    mapper = V5ToV4ActionMapper(cell_w, cell_h, sub_w, sub_h, cxy_map0) if arm_name == "B_projected_v4" else None

    sp_tab = torch.from_numpy(env.map_spatial_table()).to(device, dtype=amp_dtype)
    opp_k_table = opp_model.encode_coarse_table(sp_tab)
    arm_k_table = arm_model.encode_coarse_table(sp_tab) if arm_model is not None else None
    bit_masks_64 = _make_bit_masks_64(device)

    # Separate policy sampling RNG generators per (seed_base, seat, role)
    gen_opp = torch.Generator(device=device)
    gen_opp.manual_seed(_stable_seed_u64("policy_opp", seed_base, seat, opp_name))
    gen_arm = torch.Generator(device=device)
    gen_arm.manual_seed(_stable_seed_u64("policy_arm", seed_base, seat, arm_name))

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
    p0_is_v5 = (arm_name == "A_native_v5") and arm_is_p0
    p1_is_v5 = (arm_name == "A_native_v5") and (not arm_is_p0)

    finished = np.zeros(B, dtype=bool)
    trackers = [_new_game_tracker(arm_name, opp_name, seed_base + i, seat) for i in range(B)]
    records: List[Optional[Dict[str, Any]]] = [None] * B

    v5_at = np.zeros((B,), dtype=np.int64)
    v5_a1 = np.zeros((B,), dtype=np.int64)
    v5_a2 = np.zeros((B,), dtype=np.int64)

    kind_names = ("dart", "farm", "ace")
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
        cur_rnd_arr = np.rint(o_arm_f32[:, 0] * 40.0).astype(np.int32)

        # ---- Opponent action (always V4 neural, sim2real=True, greedy=False) ----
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

        # ---- Arm action ----
        if arm_name == "A_native_v5":
            assert ctrl is not None
            for i in range(B):
                if finished[i]:
                    v5_at[i] = v5_a1[i] = v5_a2[i] = 0
                    continue
                a, x1, x2 = ctrl.act_single(o_arm_f32[i], tm_arm_v5[i], pm_arm_v5[i], cb_arm_v5[i])
                v5_at[i], v5_a1[i], v5_a2[i] = a, x1, x2
                tr = trackers[i]
                aname = V5_ACTION_NAMES[a]
                tr["req_counts"][aname] += 1
                tr["exec_counts"][aname] += 1
                r_now = int(cur_rnd_arr[i])
                if 3 <= a <= 5:
                    sl = a - 3
                    tr["req_place_kinds"][kind_names[sl]] += 1
                    tr["exec_place_kinds"][kind_names[sl]] += 1
                    px = round(float(cxy_map0[sl, x1, 0]), 1)
                    py = round(float(cxy_map0[sl, x1, 1]), 1)
                    tr["placements"].append([r_now, sl, px, py])
                elif 9 <= a <= 15:
                    tr["req_targeting_changes"] += 1
                    tr["exec_targeting_changes"] += 1
                elif a == 24:
                    tr["req_tb_rounds"].append(r_now)
                    tr["exec_tb_rounds"].append(r_now)
                elif a == 25:
                    tr["req_bb_rounds"].append(r_now)
                    tr["exec_bb_rounds"].append(r_now)
                elif 28 <= a <= 50:
                    tr["exec_sends_count"] += 1
                    if 8 <= r_now <= 12:
                        tr["exec_r8_12_sends"] += 1
            at_arm, a1_arm, a2_arm = v5_at, v5_a1, v5_a2

        elif arm_name == "B_projected_v4":
            assert ctrl is not None and mapper is not None
            env.get_spatial_type_masks_into(arm_pi, v4_tm_arm)
            for i in range(B):
                if finished[i]:
                    v5_at[i] = v5_a1[i] = v5_a2[i] = 0
                    continue
                pm = pm_arm_v5[i].copy()
                # Exact match to OpponentPool.teacher_labels in rl/distill_dfa_skills_v4.py:
                # 1. Disable V5 per-slot targeting/ace-path mutations
                pm[3:10] = 0
                # 2. Support-Dart upgrade guard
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
                    m0_new = m0
                    for s in sup_dart_slots:
                        m0_new &= (~(1 << s) & 0xFFFFFFFF)
                    if m0_new != m0:
                        trackers[i]["mismatch_breakdown"]["support_dart_guard_triggers"] += 1
                    pm[0] = np.uint32(m0_new)

                a, x1, x2 = ctrl.act_single(o_arm_f32[i], tm_arm_v5[i], pm, cb_arm_v5[i])
                v5_at[i], v5_a1[i], v5_a2[i] = a, x1, x2

            et, ec, ef, _, _ = mapper.map_batch(
                env, v5_at, v5_a1, o_arm_f32, v4_tm_arm, player_idx=arm_pi
            )
            for i in range(B):
                if finished[i]:
                    et[i] = ec[i] = ef[i] = 0
                    continue
                tr = trackers[i]
                a = int(v5_at[i])
                x1 = int(v5_a1[i])
                e_t = int(et[i])
                r_now = int(cur_rnd_arr[i])
                tr["req_counts"][V5_ACTION_NAMES[a]] += 1
                tr["exec_counts"][V4_ACTION_NAMES[e_t]] += 1

                if 3 <= a <= 5:
                    tr["req_place_kinds"][kind_names[a - 3]] += 1
                    if e_t == 0:
                        tr["mismatch_breakdown"]["placement_fallback"] += 1
                elif 9 <= a <= 15:
                    tr["req_targeting_changes"] += 1
                elif a == 24:
                    tr["req_tb_rounds"].append(r_now)
                elif a == 25:
                    tr["req_bb_rounds"].append(r_now)
                elif a > 2 and e_t == 0:
                    tr["mismatch_breakdown"]["nonplace_fallback"] += 1

                if 1 <= e_t <= 3:
                    sl = e_t - 1
                    tr["exec_place_kinds"][kind_names[sl]] += 1
                    px, py = _cell_sub_to_xy(int(ec[i]), int(ef[i]), cell_w, cell_h, sub_w, sub_h)
                    tr["placements"].append([r_now, sl, round(px, 1), round(py, 1)])
                    if 3 <= a <= 5:
                        tx, ty = float(cxy_map0[sl, x1, 0]), float(cxy_map0[sl, x1, 1])
                        if (px - tx) ** 2 + (py - ty) ** 2 > 16.0 ** 2:
                            tr["mismatch_breakdown"]["placement_snapped"] += 1
                elif e_t in (13, 44):
                    tr["exec_targeting_changes"] += 1
                elif e_t == 16:
                    tr["exec_tb_rounds"].append(r_now)
                elif e_t == 17:
                    tr["exec_bb_rounds"].append(r_now)
                elif e_t in V4_SEND_INDICES:
                    tr["exec_sends_count"] += 1
                    if 8 <= r_now <= 12:
                        tr["exec_r8_12_sends"] += 1

                # Record pre-step tower snapshot for post-step upgrade/sell/place mismatch check
                if e_t in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 43) and a in (3, 4, 5, 6, 7, 8):
                    tr["_pending_b_check"] = (a, x1, e_t, _decode_own_towers(o_arm_f32[i]))
                else:
                    tr["_pending_b_check"] = None
            at_arm, a1_arm, a2_arm = et, ec, ef

        else:
            # Arm C (`C_v4_skill_bc`) or replay (`v4_macro_v1`)
            assert arm_model is not None and arm_k_table is not None and h_arm is not None
            o_arm_raw = torch.from_numpy(v5_obs_to_v4_obs(obs_arm_u16)).view(torch.bfloat16).to(
                device, dtype=amp_dtype, non_blocking=True
            )
            o_arm_act = apply_sim2real_obs_mask(o_arm_raw, arm_s2r) if arm_s2r is not None else o_arm_raw
            env.get_spatial_type_masks_into(arm_pi, v4_tm_arm)
            tm_arm_g = torch.from_numpy(v4_tm_arm).to(device, non_blocking=True)
            at_c, ac_c, af_c, h_arm = act_spatial_batch_seeded(
                arm_model, env, arm_pi, o_arm_act, tm_arm_g, mi_g, arm_k_table, h_arm,
                bit_masks_64, generator=gen_arm, greedy=False,
            )
            for i in range(B):
                if finished[i]:
                    at_c[i] = ac_c[i] = af_c[i] = 0
                    continue
                tr = trackers[i]
                e_t = int(at_c[i])
                r_now = int(cur_rnd_arr[i])
                aname = V4_ACTION_NAMES[e_t]
                tr["req_counts"][aname] += 1
                tr["exec_counts"][aname] += 1
                if 1 <= e_t <= 3:
                    sl = e_t - 1
                    tr["req_place_kinds"][kind_names[sl]] += 1
                    tr["exec_place_kinds"][kind_names[sl]] += 1
                    px, py = _cell_sub_to_xy(int(ac_c[i]), int(af_c[i]), cell_w, cell_h, sub_w, sub_h)
                    tr["placements"].append([r_now, sl, round(px, 1), round(py, 1)])
                elif e_t in (13, 44):
                    tr["req_targeting_changes"] += 1
                    tr["exec_targeting_changes"] += 1
                elif e_t == 16:
                    tr["req_tb_rounds"].append(r_now)
                    tr["exec_tb_rounds"].append(r_now)
                elif e_t == 17:
                    tr["req_bb_rounds"].append(r_now)
                    tr["exec_bb_rounds"].append(r_now)
                elif e_t in V4_SEND_INDICES:
                    tr["exec_sends_count"] += 1
                    if 8 <= r_now <= 12:
                        tr["exec_r8_12_sends"] += 1
            at_arm, a1_arm, a2_arm = at_c, ac_c, af_c

        if arm_is_p0:
            at0_s, a10_s, a20_s = at_arm, a1_arm, a2_arm
            at1_s, a11_s, a21_s = at_opp, ac_opp, af_opp
        else:
            at0_s, a10_s, a20_s = at_opp, ac_opp, af_opp
            at1_s, a11_s, a21_s = at_arm, a1_arm, a2_arm

        env.step_mixed_v4_v5_into_bf16(
            p0_is_v5, p1_is_v5,
            at0_s, a10_s, a20_s, at1_s, a11_s, a21_s,
            obs0, tm0, pm0, obs1, tm1, pm1,
            rew, done, rnd, win, aw0, aw1,
            place_mode="oracle_ptr", cand_bits_p0=cand0, cand_bits_p1=cand1, map_ids=mids,
        )

        # ---- Post-step leak detection & Arm B board-diff verification ----
        d_b = done > 0.5
        obs_arm_post_u16 = obs0 if arm_is_p0 else obs1
        o_arm_post_f32 = _bf16_u16_to_f32(obs_arm_post_u16)
        # Note: obs_arm_post_u16 is already reset if done[i], so check non-done envs via obs and done envs via outcome
        for i in range(B):
            if finished[i]:
                continue
            tr = trackers[i]
            if not d_b[i]:
                # Lives norm at index 9: 150/150 == 1.0, 149/150 == 0.9933 (< 0.998 in bf16)
                if tr["first_leak_round"] is None and float(o_arm_post_f32[i, 9]) < 0.998:
                    summ = env.get_env_summary(i)
                    if summ["lives"][arm_pi] < 150:
                        tr["first_leak_round"] = int(summ["round"])
                        tr["first_leak_tick"] = int(summ["tick"])

                # Arm B post-step board-diff check
                if tr["_pending_b_check"] is not None:
                    req_a, req_slot, exec_et, before_tw = tr["_pending_b_check"]
                    after_tw = _decode_own_towers(o_arm_post_f32[i])
                    if req_a in (3, 4, 5):  # Placement
                        n_before = sum(1 for t in before_tw if t is not None)
                        n_after = sum(1 for t in after_tw if t is not None)
                        if n_after <= n_before:
                            tr["mismatch_breakdown"]["placement_failed"] += 1
                    elif req_a == 6:  # UpgradeP1 on req_slot
                        bt = before_tw[req_slot]
                        at_s = after_tw[req_slot]
                        if bt is None or at_s is None or at_s[1] != bt[1] + 1:
                            tr["mismatch_breakdown"]["upgrade_slot_mismatch"] += 1
                    elif req_a == 7:  # UpgradeP2 on req_slot
                        bt = before_tw[req_slot]
                        at_s = after_tw[req_slot]
                        if bt is None or at_s is None or at_s[2] != bt[2] + 1:
                            tr["mismatch_breakdown"]["upgrade_slot_mismatch"] += 1
                    elif req_a == 8:  # Sell on req_slot
                        bt = before_tw[req_slot]
                        at_s = after_tw[req_slot]
                        if bt is not None and at_s is not None and at_s[0] == bt[0] and at_s[1] == bt[1] and at_s[2] == bt[2]:
                            tr["mismatch_breakdown"]["sell_slot_mismatch"] += 1
                    tr["_pending_b_check"] = None
            else:
                # Episode finished on this step!
                w = int(win[i])
                arm_w = w if arm_is_p0 else -w
                # If arm lost without having recorded a prior leak, the fatal leak occurred on this step
                if arm_w < 0 and tr["first_leak_round"] is None:
                    tr["first_leak_round"] = int(rnd[i])
                    tr["first_leak_tick"] = int((_step + 1) * frame_skip)
                finished[i] = True
                records[i] = _finalize_game_record(tr, arm_w, int(rnd[i]))

        if d_b.any():
            dg = torch.from_numpy(d_b).to(device)
            h_opp[:, dg, :] = 0.0
            if h_arm is not None:
                h_arm[:, dg, :] = 0.0

    # Ensure every game finalized cleanly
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
    tb_counts = [len(r["executed_actions_summary"]["tower_boost_rounds"]) for r in records]
    bb_counts = [len(r["executed_actions_summary"]["bloon_boost_rounds"]) for r in records]
    place_counts = [len(r["executed_actions_summary"]["placements"]) for r in records]
    tgt_req = [r["requested_actions_summary"]["targeting_changes"] for r in records]
    tgt_exec = [r["executed_actions_summary"]["targeting_changes"] for r in records]
    sends_counts = [r["executed_actions_summary"]["sends_count"] for r in records]
    r8_12_sends = [r["executed_actions_summary"]["r8_12_sends_count"] for r in records]

    out: Dict[str, Any] = {
        "n": n,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "score_pct": round(score_pct, 2),
        "p0_score_pct": round(p0_pct, 2),
        "p1_score_pct": round(p1_pct, 2),
        "p0_p1_skew_pp": round(p0_pct - p1_pct, 2),
        "avg_terminal_round": round(float(np.mean(rounds)), 2),
        "med_terminal_round": round(float(np.median(rounds)), 1),
        "leak_rate_pct": round(100.0 * len(leaks) / max(n, 1), 1),
        "avg_first_leak_round": round(float(np.mean(leaks)), 2) if leaks else None,
        "med_first_leak_round": round(float(np.median(leaks)), 1) if leaks else None,
        "avg_tower_boosts": round(float(np.mean(tb_counts)), 2),
        "avg_bloon_boosts": round(float(np.mean(bb_counts)), 2),
        "avg_placements": round(float(np.mean(place_counts)), 2),
        "avg_req_targeting": round(float(np.mean(tgt_req)), 2),
        "avg_exec_targeting": round(float(np.mean(tgt_exec)), 2),
        "avg_sends": round(float(np.mean(sends_counts)), 2),
        "avg_r8_12_sends": round(float(np.mean(r8_12_sends)), 2),
        "survive_r12_pct": round(100.0 * float(np.mean(rounds >= 13.0)), 1),
        "win_by_r12_pct": round(100.0 * sum(1 for r in records if r["outcome"] == "W" and r["terminal_round"] <= 12) / max(n, 1), 1),
        "loss_by_r12_pct": round(100.0 * sum(1 for r in records if r["outcome"] == "L" and r["terminal_round"] <= 12) / max(n, 1), 1),
    }

    if records and "v5_to_v4_mismatch_count" in records[0]:
        mm = [r["v5_to_v4_mismatch_count"] for r in records]
        keys = list(records[0]["v5_to_v4_mismatch_breakdown"].keys())
        out["avg_v5_to_v4_mismatches"] = round(float(np.mean(mm)), 2)
        out["v5_to_v4_mismatch_breakdown_per_game"] = {
            k: round(float(np.mean([r["v5_to_v4_mismatch_breakdown"][k] for r in records])), 3)
            for k in keys
        }
    return out


def paired_bootstrap_by_seed(
    rec_1: List[Dict[str, Any]],
    rec_2: List[Dict[str, Any]],
    n_resamples: int = 5000,
    boot_seed: int = 20260401,
) -> Dict[str, Any]:
    """
    Paired bootstrap over matched seeds (keeping both seats together per seed).
    Returns mean pp difference (1 - 2), 95% CI [lo, hi], and whether 95% CI excludes 0.
    """
    by_seed_1: Dict[int, List[float]] = {}
    by_seed_2: Dict[int, List[float]] = {}
    for r in rec_1:
        by_seed_1.setdefault(int(r["seed"]), []).append(float(r["score"]))
    for r in rec_2:
        by_seed_2.setdefault(int(r["seed"]), []).append(float(r["score"]))

    seeds = sorted(set(by_seed_1.keys()) & set(by_seed_2.keys()))
    assert len(seeds) > 0, "No matched seeds for paired bootstrap"
    diffs = np.empty((len(seeds),), dtype=np.float64)
    for idx, s in enumerate(seeds):
        assert len(by_seed_1[s]) == 2 and len(by_seed_2[s]) == 2, f"Seed {s} missing a seat"
        diffs[idx] = 100.0 * (np.mean(by_seed_1[s]) - np.mean(by_seed_2[s]))

    obs_mean = float(np.mean(diffs))
    rng = np.random.default_rng(boot_seed)
    idx_mat = rng.integers(0, len(seeds), size=(n_resamples, len(seeds)))
    boot_means = diffs[idx_mat].mean(axis=1)
    ci_lo = float(np.percentile(boot_means, 2.5))
    ci_hi = float(np.percentile(boot_means, 97.5))
    excludes_zero = (ci_lo > 0.0) or (ci_hi < 0.0)

    return {
        "n_seeds": len(seeds),
        "n_resamples": int(n_resamples),
        "mean_diff_pp": round(obs_mean, 2),
        "ci95_lo_pp": round(ci_lo, 2),
        "ci95_hi_pp": round(ci_hi, 2),
        "excludes_zero": bool(excludes_zero),
        "ge_10pp_and_sig": bool(abs(obs_mean) >= 10.0 and excludes_zero),
    }


def format_scorecard_md(report: Dict[str, Any]) -> str:
    prov = report["provenance"]
    p1c = report["p1_legality_check"]
    lines = [
        "# Offside DFA: Teacher Transfer Experiment Scorecard",
        "",
        "## Provenance",
        f"- **Timestamp (UTC):** `{prov['timestamp_utc']}`",
        f"- **Git Rev:** `{prov['git_rev']}`",
        f"- **SIM_PHYSICS_VERSION:** `{prov['sim_physics_version']}`",
        f"- **sim_hash:** `{prov['sim_hash']}`",
        f"- **Map:** `{prov['map_path']}` (R1 start, no archive starts, `frame_skip={prov['frame_skip']}`, `max_ticks={prov['max_ticks']}`, `sim2real=True`, `greedy=False`)",
        f"- **Matched Seeds:** `{prov['seed_start']}..{prov['seed_end']}` ({prov['n_seeds']} seeds x 2 seats = {prov['n_seeds']*2} games per cell; 3,600 total games)",
        f"- **P1 Asymmetric-Board Legality Check:** `{'PASSED' if p1c['passed'] else 'FAILED'}` "
        f"(buggy P0 lookup illegal on P1: `{p1c['p0_lookup_at_p1_occupied_was_illegal_on_p1']}`, "
        f"fixed P1 lookup legal on P1: `{p1c['p1_lookup_at_p1_occupied_is_legal_on_p1']}`, "
        f"P1 V4 exec towers after: `{p1c['p1_v4_exec_at_p0_occupied_towers_after']}`)",
        "",
        "### Checkpoint SHA-256 Digests",
        "| Label | Path | SHA-256 |",
        "| :--- | :--- | :--- |",
    ]
    for lb, info in prov["checkpoints"].items():
        lines.append(f"| `{lb}` | `{info['path']}` | `{info['sha256']}` |")

    arms = ["A_native_v5", "B_projected_v4", "C_v4_skill_bc"]
    opps = ["v4_macro_v1", "exploiter_vs_macro_v1", "exp_g3"]

    lines += [
        "",
        "## Main Scorecard (N = 400 per cell: 200 seeds x 2 seats)",
        "",
        "| Opponent | Arm | W / D / L | Score % | P0 % | P1 % | AvgR (MedR) | First Leak R (Rate) | TB / BB | Places | Tgt (Req->Exec) | B Mismatch/g |",
        "| :--- | :--- | :---: | ---: | ---: | ---: | :---: | :---: | :---: | ---: | :---: | ---: |",
    ]
    for opp in opps:
        for arm in arms:
            s = report["summary"][opp][arm]
            fl = f"R{s['avg_first_leak_round']:.1f} ({s['leak_rate_pct']:.0f}%)" if s["avg_first_leak_round"] is not None else "None (0%)"
            mm = f"{s['avg_v5_to_v4_mismatches']:.2f}" if "avg_v5_to_v4_mismatches" in s else "-"
            lines.append(
                f"| `{opp}` | `{arm}` | {s['wins']}/{s['draws']}/{s['losses']} | **{s['score_pct']:.2f}%** | "
                f"{s['p0_score_pct']:.1f}% | {s['p1_score_pct']:.1f}% | "
                f"R{s['avg_terminal_round']:.1f} (R{s['med_terminal_round']:.0f}) | {fl} | "
                f"{s['avg_tower_boosts']:.2f} / {s['avg_bloon_boosts']:.2f} | {s['avg_placements']:.1f} | "
                f"{s['avg_req_targeting']:.1f}->{s['avg_exec_targeting']:.1f} | {mm} |"
            )

    lines += [
        "",
        "## Arm B (`B_projected_v4`) Mismatch Breakdown (Per Game)",
        "",
        "| Opponent | Total Mismatch | Place Fallback | NonPlace Fallback | Upg Slot Mismatch | Sell Slot Mismatch | Place Failed | Place Snapped (>16px) | Support-Dart Guard |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for opp in opps:
        s = report["summary"][opp]["B_projected_v4"]
        bd = s["v5_to_v4_mismatch_breakdown_per_game"]
        lines.append(
            f"| `{opp}` | **{s['avg_v5_to_v4_mismatches']:.2f}** | {bd['placement_fallback']:.3f} | "
            f"{bd['nonplace_fallback']:.3f} | {bd['upgrade_slot_mismatch']:.3f} | "
            f"{bd['sell_slot_mismatch']:.3f} | {bd['placement_failed']:.3f} | "
            f"{bd['placement_snapped']:.3f} | {bd['support_dart_guard_triggers']:.3f} |"
        )

    lines += [
        "",
        "## Paired Bootstrap Differences (5,000 Resamples by Seed, Both Seats Paired)",
        "",
        "| Opponent | Comparison | Mean Diff (pp) | 95% CI (pp) | Excludes 0? | Flag (`>= 10 pp` & sig)? |",
        "| :--- | :--- | ---: | :---: | :---: | :---: |",
    ]
    for opp in opps:
        for pair_key in ("A_minus_B", "B_minus_C", "A_minus_C"):
            b = report["paired_bootstrap"][opp][pair_key]
            lines.append(
                f"| `{opp}` | `{pair_key}` | **{b['mean_diff_pp']:+.2f}** | "
                f"[{b['ci95_lo_pp']:+.2f}, {b['ci95_hi_pp']:+.2f}] | "
                f"{'YES' if b['excludes_zero'] else 'NO'} | "
                f"{'**TRIGGERED**' if b['ge_10pp_and_sig'] else 'no'} |"
            )

    dr = report["decision_rules"]
    lines += [
        "",
        "## Decision Rules Evaluation",
        f"1. **Primary (`v4_macro_v1`) `A - B` gap (`>= 10 pp`, 95% CI excludes 0):** "
        f"`{'TRIGGERED' if dr['primary_A_minus_B_ge_10pp'] else 'NOT TRIGGERED'}` "
        f"({dr['primary_A_minus_B_pp']:+.2f} pp, 95% CI [{dr['primary_A_minus_B_ci'][0]:+.2f}, {dr['primary_A_minus_B_ci'][1]:+.2f}])",
        f"2. **Primary (`v4_macro_v1`) `B - C` gap (`>= 10 pp`, 95% CI excludes 0):** "
        f"`{'TRIGGERED' if dr['primary_B_minus_C_ge_10pp'] else 'NOT TRIGGERED'}` "
        f"({dr['primary_B_minus_C_pp']:+.2f} pp, 95% CI [{dr['primary_B_minus_C_ci'][0]:+.2f}, {dr['primary_B_minus_C_ci'][1]:+.2f}])",
        f"3. **Both teachers (A & B) lose to `exp_g3` (< 50%):** "
        f"`{'TRIGGERED' if dr['both_teachers_lose_to_exp_g3'] else 'NOT TRIGGERED'}` "
        f"(Arm A = {dr['arm_A_vs_exp_g3_pct']:.2f}%, Arm B = {dr['arm_B_vs_exp_g3_pct']:.2f}%)",
    ]

    if report.get("macro_vs_exp_g3_replay") is not None:
        m = report["macro_vs_exp_g3_replay"]
        fl = f"R{m['avg_first_leak_round']:.1f} (med R{m['med_first_leak_round']:.0f}, {m['leak_rate_pct']:.0f}%)" if m["avg_first_leak_round"] is not None else "None"
        lines += [
            "",
            "## Triggered Replay: `v4_macro_v1` vs `exp_g3` (Exact Same 200 Matched Seeds x 2 Seats = 400 Games)",
            "",
            "| Matchup | W / D / L | Score % | P0 % | P1 % | AvgR (MedR) | First Leak R | Survive R12 % | Win <=R12 % | Loss <=R12 % | Avg BB | Avg Sends (R8-12) |",
            "| :--- | :---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | :---: |",
            f"| `v4_macro_v1` vs `exp_g3` | {m['wins']}/{m['draws']}/{m['losses']} | **{m['score_pct']:.2f}%** | "
            f"{m['p0_score_pct']:.1f}% | {m['p1_score_pct']:.1f}% | "
            f"R{m['avg_terminal_round']:.1f} (R{m['med_terminal_round']:.0f}) | {fl} | "
            f"{m['survive_r12_pct']:.1f}% | {m['win_by_r12_pct']:.1f}% | {m['loss_by_r12_pct']:.1f}% | "
            f"{m['avg_bloon_boosts']:.2f} | {m['avg_sends']:.1f} ({m['avg_r8_12_sends']:.1f}) |",
        ]

    return "\n".join(lines) + "\n"


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Offside DFA: Teacher Transfer Experiment")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--map-path", default="data/maps/offside.toml")
    p.add_argument("--seed-base", type=int, default=90001)
    p.add_argument("--n-seeds", type=int, default=200)
    p.add_argument("--frame-skip", type=int, default=6)
    p.add_argument("--max-ticks", type=int, default=20000)
    p.add_argument("--bootstrap-resamples", type=int, default=5000)
    p.add_argument("--out-dir", default="logs/teacher_transfer")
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
        "v4_skill_bc": REPO_ROOT / "checkpoints_step2_skills/v4_skill_bc.pt",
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

    print(f"[TeacherTransfer] Verified sim_hash={sim_hash_val} ({sim_phys_ver})", flush=True)
    print("[TeacherTransfer] Running explicit P1 asymmetric-board legality check...", flush=True)
    p1_check = verify_p1_asymmetric_legality(args.data_dir, args.map_path, args.frame_skip, args.max_ticks)
    print(f"[TeacherTransfer] P1 legality check PASSED: {p1_check}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    s2r_mask = build_sim2real_obs_mask(V4_OBS_DIM, device, amp_dtype)

    # Build shared oracle role priorities once
    probe_env = btdb_env.VecOffsideEnv(
        args.data_dir, 1, args.frame_skip, args.max_ticks, 0, 0.0, False, [args.map_path], 0, True, False, 1
    )
    cf_probe, cxy_probe = probe_env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
    role_prio = build_oracle_role_priority(args.map_path, args.data_dir, cxy_probe[0], cf_probe[0])
    del probe_env

    # Load all 4 frozen models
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

    arms = ["A_native_v5", "B_projected_v4", "C_v4_skill_bc"]
    opps = ["v4_macro_v1", "exploiter_vs_macro_v1", "exp_g3"]

    all_records: Dict[str, Dict[str, List[Dict[str, Any]]]] = {opp: {arm: [] for arm in arms} for opp in opps}

    with open(games_jsonl_path, "w", encoding="utf-8") as fp_jsonl:
        for opp in opps:
            for arm in arms:
                arm_m = models["v4_skill_bc"] if arm == "C_v4_skill_bc" else None
                arm_s2r = s2r_mask if arm == "C_v4_skill_bc" else None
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
                        opp_model=models[opp],
                        opp_s2r=s2r_mask,
                    )
                    all_records[opp][arm].extend(recs)
                    for r in recs:
                        fp_jsonl.write(json.dumps(r, separators=(",", ":")) + "\n")
                s = summarize_matchup(all_records[opp][arm])
                dt = time.perf_counter() - cell_t0
                print(
                    f"[TeacherTransfer] {arm:14s} vs {opp:21s} | "
                    f"W/D/L={s['wins']:3d}/{s['draws']:2d}/{s['losses']:3d} "
                    f"Score={s['score_pct']:6.2f}% (P0={s['p0_score_pct']:5.1f}%, P1={s['p1_score_pct']:5.1f}%) "
                    f"AvgR={s['avg_terminal_round']:4.1f} ({dt:.1f}s)",
                    flush=True,
                )

    # Summarize & run paired bootstraps
    summary: Dict[str, Dict[str, Any]] = {opp: {} for opp in opps}
    paired_boot: Dict[str, Dict[str, Any]] = {opp: {} for opp in opps}
    for opp in opps:
        for arm in arms:
            summary[opp][arm] = summarize_matchup(all_records[opp][arm])
        paired_boot[opp]["A_minus_B"] = paired_bootstrap_by_seed(
            all_records[opp]["A_native_v5"], all_records[opp]["B_projected_v4"],
            n_resamples=args.bootstrap_resamples, boot_seed=20260401,
        )
        paired_boot[opp]["B_minus_C"] = paired_bootstrap_by_seed(
            all_records[opp]["B_projected_v4"], all_records[opp]["C_v4_skill_bc"],
            n_resamples=args.bootstrap_resamples, boot_seed=20260402,
        )
        paired_boot[opp]["A_minus_C"] = paired_bootstrap_by_seed(
            all_records[opp]["A_native_v5"], all_records[opp]["C_v4_skill_bc"],
            n_resamples=args.bootstrap_resamples, boot_seed=20260403,
        )

    # Evaluate Decision Rules
    p_ab = paired_boot["v4_macro_v1"]["A_minus_B"]
    p_bc = paired_boot["v4_macro_v1"]["B_minus_C"]
    a_exp = summary["exp_g3"]["A_native_v5"]["score_pct"]
    b_exp = summary["exp_g3"]["B_projected_v4"]["score_pct"]
    both_lose_exp_g3 = (a_exp < 50.0) and (b_exp < 50.0)

    decision_rules = {
        "primary_A_minus_B_pp": p_ab["mean_diff_pp"],
        "primary_A_minus_B_ci": [p_ab["ci95_lo_pp"], p_ab["ci95_hi_pp"]],
        "primary_A_minus_B_ge_10pp": p_ab["ge_10pp_and_sig"],
        "primary_B_minus_C_pp": p_bc["mean_diff_pp"],
        "primary_B_minus_C_ci": [p_bc["ci95_lo_pp"], p_bc["ci95_hi_pp"]],
        "primary_B_minus_C_ge_10pp": p_bc["ge_10pp_and_sig"],
        "arm_A_vs_exp_g3_pct": a_exp,
        "arm_B_vs_exp_g3_pct": b_exp,
        "both_teachers_lose_to_exp_g3": both_lose_exp_g3,
    }

    macro_vs_exp_summary = None
    if both_lose_exp_g3:
        print(
            f"[TeacherTransfer] Decision Rule 2 TRIGGERED (Arm A={a_exp:.2f}%, Arm B={b_exp:.2f}% vs exp_g3). "
            f"Replaying v4_macro_v1 vs exp_g3 on exact same {args.n_seeds} matched seeds x 2 seats...",
            flush=True,
        )
        replay_recs: List[Dict[str, Any]] = []
        replay_path = out_dir / "macro_vs_exp_g3_games.jsonl"
        with open(replay_path, "w", encoding="utf-8") as fp_rep:
            for seat in (0, 1):
                recs = run_matched_batch(
                    arm_name="v4_macro_v1",
                    opp_name="exp_g3",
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
                    arm_model=models["v4_macro_v1"],
                    arm_s2r=s2r_mask,
                    opp_model=models["exp_g3"],
                    opp_s2r=s2r_mask,
                )
                replay_recs.extend(recs)
                for r in recs:
                    fp_rep.write(json.dumps(r, separators=(",", ":")) + "\n")
        macro_vs_exp_summary = summarize_matchup(replay_recs)
        print(
            f"[TeacherTransfer] v4_macro_v1 vs exp_g3 | "
            f"W/D/L={macro_vs_exp_summary['wins']}/{macro_vs_exp_summary['draws']}/{macro_vs_exp_summary['losses']} "
            f"Score={macro_vs_exp_summary['score_pct']:.2f}% AvgR={macro_vs_exp_summary['avg_terminal_round']:.1f}",
            flush=True,
        )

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
        "p1_legality_check": p1_check,
        "summary": summary,
        "paired_bootstrap": paired_boot,
        "decision_rules": decision_rules,
        "macro_vs_exp_g3_replay": macro_vs_exp_summary,
    }

    scorecard_json_path = out_dir / "scorecard.json"
    scorecard_md_path = out_dir / "scorecard.md"
    with open(scorecard_json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    md_text = format_scorecard_md(report)
    with open(scorecard_md_path, "w", encoding="utf-8") as f:
        f.write(md_text)

    print(f"[TeacherTransfer] Done in {elapsed_s:.1f}s -> {scorecard_md_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
