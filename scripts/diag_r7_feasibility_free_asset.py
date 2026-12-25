"""
R7 Cheap Diagnostic #2 — v2026.5 DFA Feasibility + 4-Arm CRN Free-Asset Probe
(`scripts/diag_r7_feasibility_free_asset.py`, NO training, ZERO Rust/TOML edits).

Part 2A — DFAReferenceController Feasibility on btdb-sim-v2026.5-parity:
  Evaluates DFAReferenceController(mode="outscale", close_round=20, wait1_only=True, oracle_ptr)
  on 400 mirrored games/cell (fresh seeds 103201..103400, paired-by-seed bootstrap 95% CIs) vs:
    1. s2_stage2_unlocked         (v2026.5)
    2. c3_t256_fork25             (v2026.4, allow_hash_mismatch=True)
    3. exp_e2_cross_vs_s2_stage2  (v2026.5 R13 Rainbow exploiter)
    4. exp_v4_vs_v5_3c            (v2026.4 R11 Lead+Zebra exploiter, allow_hash_mismatch=True)

Part 2B — 4-Arm CRN Free-Asset Probe on s2_stage2_unlocked:
  Harvests 100 R4-R8 roots per opponent (c3_t256_fork25, c3_t128_fork25, exp_e2_cross_vs_s2_stage2)
  with exact snapshots & synced GRU states (h_p0, h_p1), then runs R=8 paired CRN rollouts/root
  across 4 arms (patched cleanly via pure-Python EnvSnapshot JSON bytes; zero Rust edits):
    1. control:       unaltered root state
    2. free_2_0_farm: +1 free 2-0 Banana Plantation ($3,000 build value) at top legal oracle Farm spot
    3. equal_cash:    +$3,000 free cash
    4. equal_defense: +1 free 4-1 Juggernaut ($2,990 in v2026.5) at top legal oracle Dart/Jugg spot + $10 cash (= exact $3,000)

Outputs under `logs/r7_diagnostics/`:
  - `feasibility_free_asset_report.md`
  - `feasibility_free_asset_report.json`
  - `feasibility_games.jsonl`
  - `free_asset_roots.jsonl`
"""

from __future__ import annotations

import argparse
import collections
import copy
import datetime as _dt
import json
import math
import os
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("RAYON_NUM_THREADS", str(max(1, (os.cpu_count() or 12) - 1)))

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import btdb_env
from rl.train_spatial import (
    OBS_GLOBAL_DIM,
    SPATIAL_NUM_TYPES,
    SPATIAL_WORDS,
    V4_MASK_VERSION,
    V4_OBS_DIM,
    SpatialDFAGruPolicy,
    _make_bit_masks_64,
    _make_v4_swap_cols,
    apply_sim2real_obs_mask as apply_v4_sim2real,
    build_sim2real_obs_mask as build_v4_sim2real_mask,
    load_spatial_model,
    u64_to_i64_view,
    unpack_u64_bits_64,
    unpack_u64_bits_1200,
)
from rl.train_v5 import (
    NUM_TOWER_SLOTS,
    OWN_TOWERS_END,
    OWN_TOWERS_START,
    TOWER_FEAT_DIM,
    V5_NUM_PTR_TYPES,
    V5_NUM_TYPES,
    V5_OBS_DIM,
    V5_ORACLE_K_DEFAULT,
)
from scripts.eval_decoding_ablation import _act_spatial_stateless
from scripts.eval_step0_calibration import (
    HEAD_P0_COARSE,
    HEAD_P0_FINE,
    HEAD_P0_TYPE,
    HEAD_P1_COARSE,
    HEAD_P1_FINE,
    HEAD_P1_TYPE,
    bootstrap_single_ci,
    spatial_temp_of,
)
from scripts.eval_teacher_transfer import V4_ACTION_NAMES, git_short_rev
from scripts.run_v4_rush_lock_probe import (
    EXPECTED_SIM_HASH,
    HASH_V2026_4,
    _verify_ckpt,
    _verify_env_v2026_5,
)
from scripts.test_dfa_feasibility import (
    ACT_WAIT1,
    DFAReferenceController,
    MatchTelemetry,
    _bf16_u16_to_f32,
    build_oracle_role_priority,
)

DATA_DIR = "data"
MAP_PATH = "data/maps/offside.toml"
LOG_DIR = REPO_ROOT / "logs" / "r7_diagnostics"

FRAME_SKIP = 6
MAX_TICKS = 20000
MAX_TICKS_PROBE = 24000
BOOT_RESAMPLES = 5000
PERM_RESAMPLES = 10000

# Part 2A config: 400 mirrored games/cell (seeds 103201..103400)
FEAS_SEED_BASE = 103201
FEAS_N_SEEDS = 200
FEAS_BATCH = 64

FEAS_OPPONENTS: List[Dict[str, Any]] = [
    {
        "name": "s2_stage2_unlocked",
        "path": REPO_ROOT / "checkpoints_v4_rushlock/s2_stage2_unlocked/spatial_latest.pt",
        "expected_hash": EXPECTED_SIM_HASH,
    },
    {
        "name": "c3_t256_fork25",
        "path": REPO_ROOT / "checkpoints_phase2_c3/c3_t256_fork25/spatial_latest.pt",
        "expected_hash": HASH_V2026_4,
    },
    {
        "name": "exp_e2_cross_vs_s2_stage2",
        "path": REPO_ROOT / "checkpoints_v4_rushlock/exp_e2_cross_vs_s2_stage2_unlocked/spatial_latest.pt",
        "expected_hash": EXPECTED_SIM_HASH,
    },
    {
        "name": "exp_v4_vs_v5_3c",
        "path": REPO_ROOT / "checkpoints_phase3c/exp_v4_vs_v5_3c/spatial_latest.pt",
        "expected_hash": HASH_V2026_4,
    },
]

# Part 2B config: 4-Arm CRN Free-Asset Probe on s2_stage2_unlocked
SUBJECT_CKPT = REPO_ROOT / "checkpoints_v4_rushlock/s2_stage2_unlocked/spatial_latest.pt"
PROBE_OPPONENTS: List[Dict[str, Any]] = [
    {
        "name": "c3_t256_fork25",
        "path": REPO_ROOT / "checkpoints_phase2_c3/c3_t256_fork25/spatial_latest.pt",
        "expected_hash": HASH_V2026_4,
    },
    {
        "name": "c3_t128_fork25",
        "path": REPO_ROOT / "checkpoints_phase2_c3/c3_t128_fork25/spatial_latest.pt",
        "expected_hash": HASH_V2026_4,
    },
    {
        "name": "exp_e2_cross_vs_s2_stage2",
        "path": REPO_ROOT / "checkpoints_v4_rushlock/exp_e2_cross_vs_s2_stage2_unlocked/spatial_latest.pt",
        "expected_hash": EXPECTED_SIM_HASH,
    },
]
PROBE_N_ROOTS = 100
PROBE_R = 8
PROBE_ARMS = ("control", "free_2_0_farm", "equal_cash", "equal_defense")
PROBE_SEED_BASE = 103501

# Exact v2026.5 round spawn_end_s for R1..R10 from data/rounds.toml
ROUND_SPAWN_END_S: Dict[int, float] = {
    1: 11.277,
    2: 11.60,
    3: 13.06,
    4: 20.28,
    5: 17.165,
    6: 11.85,
    7: 14.25,
    8: 12.30,
    9: 11.54,
    10: 11.92,
}

# Exact footprint radii from data/towers.toml
FOOTPRINT_BY_KIND: Dict[str, float] = {
    "DartMonkey": 8.0,
    "BananaFarm": 28.0,
    "MonkeyAce": 18.0,
}

IDX_PLACE_FARM = V4_ACTION_NAMES.index("PlaceFarm")
IDX_UPG_FARM_P1 = V4_ACTION_NAMES.index("UpgFarmP1")
IDX_SELL_FARM = V4_ACTION_NAMES.index("SellFarm")
IDX_SMFC = V4_ACTION_NAMES.index("ActSMFC")
IDX_GZ = V4_ACTION_NAMES.index("ActGZ")


def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _log(msg: str) -> None:
    line = f"[{_utc_now()}][Diag2] {msg}"
    print(line, flush=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with open(LOG_DIR / "diag2_feas_free_asset.log", "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


# =============================================================================
# Part 2A: DFAReferenceController Feasibility (400 mirrored games/cell)
# =============================================================================

@torch.no_grad()
def _eval_dfa_vs_v4_mirrored(
    opp_name: str,
    v4_ckpt_path: Path,
    expected_hash: str,
    seed_base: int,
    n_seeds: int,
    batch_size: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    games_fh: Any,
    boot_seed: int,
) -> Dict[str, Any]:
    _verify_ckpt(v4_ckpt_path, expected_hash)
    allow_mm = (expected_hash != EXPECTED_SIM_HASH)
    v4_model, v4_ckpt = load_spatial_model(
        str(v4_ckpt_path),
        device,
        expected_sim_hash=EXPECTED_SIM_HASH,
        allow_hash_mismatch=allow_mm,
        for_training=False,
    )
    v4_model = v4_model.to(device=device, dtype=amp_dtype).eval()
    if device.type == "cuda":
        v4_model.gru.flatten_parameters()
    v4_s2r = build_v4_sim2real_mask(V4_OBS_DIM, device, amp_dtype)
    bit_masks_64 = _make_bit_masks_64(device)
    sp_t = spatial_temp_of("stochastic")
    arange_cache: Dict[int, torch.Tensor] = {}

    tel_all = MatchTelemetry(batch_size)
    game_records: List[Dict[str, Any]] = []

    for dfa_is_p0 in (True, False):
        seat = 0 if dfa_is_p0 else 1
        v4_pi = 1 if dfa_is_p0 else 0
        h_type = HEAD_P1_TYPE if dfa_is_p0 else HEAD_P0_TYPE
        h_coarse = HEAD_P1_COARSE if dfa_is_p0 else HEAD_P0_COARSE
        h_fine = HEAD_P1_FINE if dfa_is_p0 else HEAD_P0_FINE

        for ch_start in range(0, n_seeds, batch_size):
            B = min(batch_size, n_seeds - ch_start)
            cur_seed_base = seed_base + ch_start
            env = btdb_env.VecOffsideEnv(
                DATA_DIR, B, FRAME_SKIP, MAX_TICKS, 0, 0.0, False, [MAP_PATH], 0, True, False, cur_seed_base
            )
            env.set_wait1_only(True)
            cf_np, cxy_np = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
            role_prio = build_oracle_role_priority(MAP_PATH, DATA_DIR, cxy_np[0], cf_np[0])
            ctrl = DFAReferenceController(role_prio, cf_np[0], mode="outscale", close_round=20)

            sp_tab = torch.from_numpy(env.map_spatial_table()).to(device, dtype=amp_dtype)
            v4_k_table = v4_model.encode_coarse_table(sp_tab).contiguous()

            obs0_np = np.empty((B, V5_OBS_DIM), dtype=np.uint16)
            tm0_np = np.empty((B, V5_NUM_TYPES), dtype=np.bool_)
            pm0_np = np.empty((B, V5_NUM_PTR_TYPES), dtype=np.uint32)
            obs1_np = np.empty((B, V5_OBS_DIM), dtype=np.uint16)
            tm1_np = np.empty((B, V5_NUM_TYPES), dtype=np.bool_)
            pm1_np = np.empty((B, V5_NUM_PTR_TYPES), dtype=np.uint32)
            cand0_np = np.empty((B, 3, 2), dtype=np.uint64)
            cand1_np = np.empty((B, 3, 2), dtype=np.uint64)
            v4_tm_np = np.empty((B, SPATIAL_NUM_TYPES), dtype=np.bool_)
            rew_np = np.empty((B,), dtype=np.float32)
            done_np = np.empty((B,), dtype=np.float32)
            rnd_np = np.empty((B,), dtype=np.int32)
            win_np = np.empty((B,), dtype=np.int32)
            aw0_np = np.ones((B,), dtype=np.uint8)
            aw1_np = np.ones((B,), dtype=np.uint8)
            mids_np = np.empty((B,), dtype=np.int64)

            at_dfa = np.zeros((B,), dtype=np.int64)
            a1_dfa = np.zeros((B,), dtype=np.int64)
            a2_dfa = np.zeros((B,), dtype=np.int64)

            env.reset_v5_into_bf16(
                obs0_np, tm0_np, pm0_np,
                place_mode="oracle_ptr", cand_bits_p0=cand0_np,
                obs_p1=obs1_np, type_mask_p1=tm1_np, ptr_mask_p1=pm1_np, cand_bits_p1=cand1_np,
                map_ids=mids_np,
            )
            aw0_np.fill(1)
            aw1_np.fill(1)
            h_v4 = v4_model.init_hidden(B, device, dtype=amp_dtype)
            seeds_i64 = torch.arange(cur_seed_base, cur_seed_base + B, dtype=torch.int64, device=device)
            finished = np.zeros(B, dtype=bool)

            tel_all.batch_size = B
            tel_all.reset_batch()

            max_steps = (MAX_TICKS // FRAME_SKIP) + 16
            for step in range(max_steps):
                o_dfa_u16 = obs0_np if dfa_is_p0 else obs1_np
                tm_dfa = tm0_np if dfa_is_p0 else tm1_np
                pm_dfa = pm0_np if dfa_is_p0 else pm1_np
                cb_dfa = cand0_np if dfa_is_p0 else cand1_np
                o_dfa_f32 = _bf16_u16_to_f32(o_dfa_u16)

                for i in range(B):
                    if finished[i]:
                        at_dfa[i] = ACT_WAIT1
                        a1_dfa[i] = 0
                        a2_dfa[i] = 0
                        continue
                    a, x1, x2 = ctrl.act_single(o_dfa_f32[i], tm_dfa[i], pm_dfa[i], cb_dfa[i])
                    at_dfa[i] = a
                    a1_dfa[i] = x1
                    a2_dfa[i] = x2
                    tel_all.record_step(i, o_dfa_f32[i], a, x1)

                o_v4_u16 = obs1_np if dfa_is_p0 else obs0_np
                o_v4_priv = torch.from_numpy(o_v4_u16).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
                o_v4_act = apply_v4_sim2real(o_v4_priv[:, :V4_OBS_DIM], v4_s2r)
                mi_g = torch.from_numpy(mids_np).to(device, non_blocking=True)
                env.get_spatial_type_masks_into(v4_pi, v4_tm_np)
                v4_tm_g = v4_model.mask_legacy_action_types(
                    torch.from_numpy(v4_tm_np).to(device, non_blocking=True)
                )
                at4, ac4, af4, h_v4 = _act_spatial_stateless(
                    v4_model, env, v4_pi, o_v4_act, v4_tm_g, mi_g, v4_k_table, h_v4,
                    bit_masks_64, seeds_i64, step, h_type, h_coarse, h_fine, 1.0, sp_t, arange_cache,
                )

                if dfa_is_p0:
                    at0, a10, a20 = at_dfa, a1_dfa, a2_dfa
                    at1, a11, a21 = at4, ac4, af4
                else:
                    at0, a10, a20 = at4, ac4, af4
                    at1, a11, a21 = at_dfa, a1_dfa, a2_dfa

                env.step_mixed_v4_v5_into_bf16(
                    dfa_is_p0, (not dfa_is_p0),
                    at0, a10, a20, at1, a11, a21,
                    obs0_np, tm0_np, pm0_np, obs1_np, tm1_np, pm1_np,
                    rew_np, done_np, rnd_np, win_np, aw0_np, aw1_np,
                    place_mode="oracle_ptr", cand_bits_p0=cand0_np, cand_bits_p1=cand1_np, map_ids=mids_np,
                )

                done_mask = done_np > 0.5
                if done_mask.any():
                    just_done = done_mask & (~finished)
                    for i in np.flatnonzero(just_done):
                        finished[i] = True
                        wc = int(win_np[i])
                        dfa_wc = wc if dfa_is_p0 else -wc
                        r_end = int(rnd_np[i])
                        tel_all.record_done(i, dfa_wc, r_end, o_dfa_f32[i])
                        sc = 1.0 if dfa_wc > 0 else (0.0 if dfa_wc < 0 else 0.5)
                        rec = {
                            "opponent": opp_name,
                            "seed": int(cur_seed_base + i),
                            "seat": seat,
                            "outcome": int(dfa_wc),
                            "score": sc,
                            "round": r_end,
                        }
                        game_records.append(rec)
                        games_fh.write(json.dumps(rec) + "\n")
                    d_gpu = torch.from_numpy(done_mask).to(device)
                    h_v4[:, d_gpu, :] = 0.0
                if finished.all():
                    break

    summ = tel_all.summarize()
    ci = bootstrap_single_ci(game_records, n_resamples=BOOT_RESAMPLES, boot_seed=boot_seed)
    r_arr = np.asarray([g["round"] for g in game_records], dtype=np.float64)
    p0_g = [g for g in game_records if g["seat"] == 0]
    p1_g = [g for g in game_records if g["seat"] == 1]
    summ["wdl"] = f"{summ['wins']}-{summ['draws']}-{summ['losses']}"
    summ["wr_pct"] = ci["mean_pct"]
    summ["ci95_lo_pct"] = ci["ci95_lo_pct"]
    summ["ci95_hi_pct"] = ci["ci95_hi_pct"]
    summ["p0_wr_pct"] = round(100.0 * sum(g["score"] for g in p0_g) / max(len(p0_g), 1), 2)
    summ["p1_wr_pct"] = round(100.0 * sum(g["score"] for g in p1_g) / max(len(p1_g), 1), 2)
    summ["r20_pct"] = round(100.0 * float((r_arr >= 20.0).mean()), 1)
    summ["opponent_update"] = int(v4_ckpt.get("update", -1))
    _log(
        f"[2A] DFA Ref vs {opp_name:26s}: {summ['wdl']:11s} | {summ['wr_pct']:6.2f}% "
        f"[{summ['ci95_lo_pct']:5.1f}, {summ['ci95_hi_pct']:5.1f}] (P0={summ['p0_wr_pct']:.1f}%, P1={summ['p1_wr_pct']:.1f}%) | "
        f"AvgR={summ['avg_round']:.2f} R20+={summ['r20_pct']:.1f}% | "
        f"UpgFP1={summ['upg_farm_p1']:.2f} Max2-0+={summ['max_plantation']:.2f} SMFC={summ['smfc_acts']:.2f}"
    )
    return summ


# =============================================================================
# Part 2B: Pure-Python EnvSnapshot Patching & 4-Arm CRN Free-Asset Probe
# =============================================================================

def _split_snap_bytes(raw: bytes) -> Tuple[bytes, Dict[str, Any]]:
    magic = b"BTDBSNAP\x01"
    if not raw.startswith(magic) or len(raw) < len(magic) + 24:
        raise ValueError(f"Invalid EnvSnapshot header/magic (len={len(raw)}, head={raw[:16]!r})")
    # Layout: magic (9B) + map_idx (4B) + start_round (4B) + prev_round (4B) + rng_state (8B) + slug_len (4B) + slug + json
    slug_len = int(struct.unpack_from("<I", raw, len(magic) + 20)[0])
    jstart = len(magic) + 24 + slug_len
    if jstart >= len(raw) or raw[jstart : jstart + 1] != b"{":
        raise ValueError(f"Unexpected EnvSnapshot JSON start at offset {jstart} (slug_len={slug_len})")
    return raw[:jstart], json.loads(raw[jstart:].decode("utf-8"))


def _join_snap_bytes(header: bytes, state: Dict[str, Any]) -> bytes:
    return header + json.dumps(state, separators=(",", ":")).encode("utf-8")


def _find_top_legal_spot(
    towers: List[Dict[str, Any]],
    candidates_xy: np.ndarray,
    new_radius: float,
    margin_px: float = 0.5,
) -> Optional[Tuple[float, float]]:
    for xy in candidates_xy:
        x, y = float(xy[0]), float(xy[1])
        ok = True
        for t in towers:
            other_r = FOOTPRINT_BY_KIND.get(str(t["kind"]), 18.0)
            min_d = new_radius + other_r + margin_px
            dx = x - float(t["x"])
            dy = y - float(t["y"])
            if dx * dx + dy * dy < min_d * min_d:
                ok = False
                break
        if ok:
            return (x, y)
    return None


def _make_tower_dict(
    tower_id: int,
    obs_slot: int,
    kind: str,
    x: float,
    y: float,
    path1: int,
    path2: int,
    total_invested: float,
    bunches_emitted: int = 0,
) -> Dict[str, Any]:
    return {
        "id": int(tower_id),
        "kind": kind,
        "obs_slot": int(obs_slot),
        "x": float(x),
        "y": float(y),
        "path1": int(path1),
        "path2": int(path2),
        "total_invested": float(total_invested),
        "target_mode": "First",
        "attack_timer": 0.0,
        "ability_cooldown": 0.0,
        "pops": 0,
        "smfc_remaining_s": 0.0,
        "bunches_emitted_this_round": int(bunches_emitted),
        "bank_balance": 0.0,
        "flight_path": "Circle",
        "flight_phase": 0.0,
        "phase_cos": 1.0,
        "phase_sin": 0.0,
        "plane_x": float(x),
        "plane_y": float(y),
        "plane_dx": 0.0,
        "plane_dy": -1.0,
        "pineapple_timer": 1.25,
        "spectre_next_bomb": False,
        "ace_path_cd_s": 0.0,
        "ace_lobe": 0,
        "ace_lobe_armed": False,
        "target_cd_s": 0.0,
        "secondary_timer": 0.0,
        "tertiary_timer": 0.0,
        "ability_active_s": 0.0,
        "attack_count": 0,
        "mortar_target": [float(x), float(y)],
        "sub_submerged": False,
        "spike_drop_range": 0.0,
        "spike_drop": [0.0, 0.0, 0.0],
        "village_rate_mult": 1.0,
        "village_range_mult": 1.0,
        "village_pierce_bonus": 0,
        "village_camo": False,
        "village_mib": False,
        "village_cd_mult": 1.0,
        "village_cash_mult": 1.0,
    }


def _push_free_tower(p0: Dict[str, Any], state: Dict[str, Any], kind: str, x: float, y: float, p1: int, p2: int, invested: float) -> None:
    slots = p0["slot_to_vec_idx"]
    free_slot = next((s for s in range(24) if int(slots[s]) == 255), None)
    assert free_slot is not None, "No free tower observation slot (<24 towers required)"
    vec_idx = len(p0["towers"])
    tid = int(p0["next_entity_id"])
    p0["next_entity_id"] = tid + 1

    bunches_emitted = 0
    if kind == "BananaFarm" and float(state.get("pregame_remaining_s", 0.0)) <= 0.0:
        rnd = int(state.get("round", 1))
        rel = float(state.get("round_elapsed_s", 0.0))
        if rnd > 0 and rel > 0.0:
            rdur = max(8.0, ROUND_SPAWN_END_S.get(rnd, 14.0))
            rfrac = min(1.0, max(0.0, rel / rdur))
            tot_b = (2, 3, 7, 15, 6)[p1]
            bunches_emitted = min(tot_b, int(math.ceil(rfrac * tot_b)))

    td = _make_tower_dict(tid, free_slot, kind, x, y, p1, p2, invested, bunches_emitted=bunches_emitted)
    p0["towers"].append(td)
    slots[free_slot] = vec_idx
    p0["towers_version"] = (int(p0["towers_version"]) + 1) & 0xFFFFFFFF
    p0["towers_obs_version"] = (int(p0["towers_obs_version"]) + 1) & 0xFFFFFFFF


def _build_4arm_snapshots(
    raw_bytes: bytes,
    farm_xy_cand: np.ndarray,
    jugg_xy_cand: np.ndarray,
) -> Optional[Dict[str, bytes]]:
    header, base_state = _split_snap_bytes(raw_bytes)
    p0_base = base_state["players"][0]
    if len(p0_base["towers"]) >= 23:
        return None
    f_spot = _find_top_legal_spot(p0_base["towers"], farm_xy_cand, FOOTPRINT_BY_KIND["BananaFarm"])
    j_spot = _find_top_legal_spot(p0_base["towers"], jugg_xy_cand, FOOTPRINT_BY_KIND["DartMonkey"])
    if f_spot is None or j_spot is None:
        return None

    # Arm 0: control (byte-identical)
    out: Dict[str, bytes] = {"control": raw_bytes}

    # Arm 1: free_2_0_farm ($1,100 + $400 + $1,500 = $3,000 exact)
    st_farm = copy.deepcopy(base_state)
    _push_free_tower(st_farm["players"][0], st_farm, "BananaFarm", f_spot[0], f_spot[1], 2, 0, 3000.0)
    out["free_2_0_farm"] = _join_snap_bytes(header, st_farm)

    # Arm 2: equal_cash (+$3,000.0 free cash)
    st_cash = copy.deepcopy(base_state)
    st_cash["players"][0]["cash"] = float(st_cash["players"][0]["cash"]) + 3000.0
    out["equal_cash"] = _join_snap_bytes(header, st_cash)

    # Arm 3: equal_defense (4-1 Juggernaut = $200+$90+$160+$500+$1,900+$140 = $2,990 in v2026.5 + $10 cash = exact $3,000.0)
    st_def = copy.deepcopy(base_state)
    _push_free_tower(st_def["players"][0], st_def, "DartMonkey", j_spot[0], j_spot[1], 4, 1, 2990.0)
    st_def["players"][0]["cash"] = float(st_def["players"][0]["cash"]) + 10.0
    out["equal_defense"] = _join_snap_bytes(header, st_def)

    return out


@dataclass
class FreeAssetRoot:
    opponent: str
    root_idx: int
    seed: int
    round: int
    tick: int
    cash: float
    eco: float
    lives: int
    opp_lives: int
    arm_bytes: Dict[str, bytes]
    h_p0: torch.Tensor
    h_p1: torch.Tensor


def _gumbel_noise(shape: Tuple[int, ...], device: torch.device, gen: torch.Generator) -> torch.Tensor:
    u = torch.empty(shape, dtype=torch.float32, device=device)
    u.uniform_(1e-6, 1.0 - 1e-6, generator=gen)
    return -torch.log(-torch.log(u))


@torch.no_grad()
def _act_v4_crn(
    model: SpatialDFAGruPolicy,
    env: btdb_env.VecOffsideEnv,
    player_idx: int,
    obs_act_gpu: torch.Tensor,
    tmask_gpu: torch.Tensor,
    mids_gpu: torch.Tensor,
    k_tab: torch.Tensor,
    h: torch.Tensor,
    bm64: torch.Tensor,
    g_type: torch.Tensor,
    g_coarse: torch.Tensor,
    g_fine: torch.Tensor,
    amp_dtype: torch.dtype,
    c_bits_scratch: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, torch.Tensor]:
    S = obs_act_gpu.shape[0]
    device = obs_act_gpu.device
    tmask_safe = model.mask_legacy_action_types(tmask_gpu)
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
        t_logits, _, h_out, h_new = model.forward_trunk_step(obs_act_gpu, h)
    at_g = (t_logits.float().masked_fill(~tmask_safe, -1e9) + g_type).argmax(dim=-1)
    at_np = at_g.cpu().numpy().astype(np.int64)
    ac_np = np.zeros(S, dtype=np.int64)
    af_np = np.zeros(S, dtype=np.int64)

    p_idx_np = np.flatnonzero((at_np >= 1) & (at_np <= 3))
    if p_idx_np.size > 0:
        slots_np = at_np[p_idx_np] - 1
        k_p = int(p_idx_np.size)
        env.get_spatial_coarse_bits_into(player_idx, p_idx_np, slots_np, c_bits_scratch[:k_p])
        cb_g = torch.from_numpy(u64_to_i64_view(c_bits_scratch[:k_p])).to(device, non_blocking=True)
        cmask = unpack_u64_bits_1200(cb_g, bm64)
        p_idx_g = torch.from_numpy(p_idx_np).to(device, non_blocking=True)
        slots_g = torch.from_numpy(slots_np).to(device, non_blocking=True)
        h_p = h_out.index_select(0, p_idx_g)
        m_p = mids_gpu.index_select(0, p_idx_g)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            c_logits = model.coarse_logits_for_placements(h_p, slots_g, m_p, k_tab)
        ac_g = (c_logits.float().masked_fill(~cmask, -1e9) + g_coarse.index_select(0, p_idx_g)).argmax(dim=-1)
        ac_p_np = ac_g.cpu().numpy().astype(np.int64)
        fb_u64 = env.get_spatial_fine_bits(player_idx, p_idx_np, slots_np, ac_p_np)
        fb_g = torch.from_numpy(u64_to_i64_view(fb_u64)).to(device, non_blocking=True)
        fmask = unpack_u64_bits_64(fb_g, bm64)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            f_logits = model.fine_logits_for_placements(h_p, slots_g, m_p, ac_g, k_tab)
        af_g = (f_logits.float().masked_fill(~fmask, -1e9) + g_fine.index_select(0, p_idx_g)).argmax(dim=-1)
        ac_np[p_idx_np] = ac_p_np
        af_np[p_idx_np] = af_g.cpu().numpy().astype(np.int64)

    return at_np, ac_np, af_np, h_new


@torch.no_grad()
def _harvest_r4_r8_roots(
    opp_name: str,
    m_subj: SpatialDFAGruPolicy,
    m_opp: SpatialDFAGruPolicy,
    n_roots: int,
    seed_base: int,
    farm_xy_cand: np.ndarray,
    jugg_xy_cand: np.ndarray,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> List[FreeAssetRoot]:
    B = int(n_roots) + 24  # buffer in case any game dies before target round
    env = btdb_env.VecOffsideEnv(
        DATA_DIR, B, FRAME_SKIP, MAX_TICKS_PROBE, 0, 0.0, False, [MAP_PATH], 0, True, False, seed_base
    )
    sp_tab = torch.from_numpy(env.map_spatial_table()).to(device, dtype=amp_dtype)
    k0 = m_subj.encode_coarse_table(sp_tab).contiguous()
    k1 = m_opp.encode_coarse_table(sp_tab).contiguous()
    s2r = build_v4_sim2real_mask(V4_OBS_DIM, device, amp_dtype)
    bm64 = _make_bit_masks_64(device)
    swap_cols = _make_v4_swap_cols(device)
    sp_t = spatial_temp_of("stochastic")
    arange_cache: Dict[int, torch.Tensor] = {}

    obs0 = np.empty((B, V4_OBS_DIM), dtype=np.uint16)
    tm0 = np.empty((B, SPATIAL_NUM_TYPES), dtype=np.bool_)
    obs1_c = np.empty((B, OBS_GLOBAL_DIM), dtype=np.uint16)
    tm1 = np.empty((B, SPATIAL_NUM_TYPES), dtype=np.bool_)
    mids = np.empty((B,), dtype=np.int64)
    rew = np.empty((B,), dtype=np.float32)
    done = np.empty((B,), dtype=np.float32)
    rnd = np.ones((B,), dtype=np.int32)
    win = np.empty((B,), dtype=np.int32)

    env.reset_spatial_into_bf16(obs0, tm0, None, obs_p1=obs1_c, type_mask_p1=tm1, map_ids=mids)
    h0 = m_subj.init_hidden(B, device, dtype=amp_dtype)
    h1 = m_opp.init_hidden(B, device, dtype=amp_dtype)
    o1_full = torch.empty((B, V4_OBS_DIM), dtype=amp_dtype, device=device)
    seeds_i64 = torch.arange(seed_base, seed_base + B, dtype=torch.int64, device=device)

    target_rounds = np.array([4 + (i % 5) for i in range(B)], dtype=np.int32)
    captured = np.zeros(B, dtype=bool)
    finished = np.zeros(B, dtype=bool)
    roots: List[FreeAssetRoot] = []

    for step in range(2500):
        if len(roots) >= n_roots or (captured | finished).all():
            break

        # Check capture BEFORE stepping so h0/h1 are exact states entering this step!
        elig = (~captured) & (~finished) & (rnd >= target_rounds) & (rnd <= 8)
        if elig.any():
            for i in np.flatnonzero(elig):
                if len(roots) >= n_roots:
                    break
                raw_b = bytes(env.snapshot_env_bytes(int(i)))
                arm_map = _build_4arm_snapshots(raw_b, farm_xy_cand, jugg_xy_cand)
                if arm_map is None:
                    continue
                summ = env.get_env_summary(int(i))
                captured[i] = True
                roots.append(
                    FreeAssetRoot(
                        opponent=opp_name,
                        root_idx=len(roots),
                        seed=int(seed_base + i),
                        round=int(summ["round"]),
                        tick=int(summ["tick"]),
                        cash=float(summ["cash"][0]),
                        eco=float(summ["eco"][0]),
                        lives=int(summ["lives"][0]),
                        opp_lives=int(summ["lives"][1]),
                        arm_bytes=arm_map,
                        h_p0=h0[0, i].detach().float().cpu().clone(),
                        h_p1=h1[0, i].detach().float().cpu().clone(),
                    )
                )

        if len(roots) >= n_roots:
            break

        o0_raw = torch.from_numpy(obs0).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
        o1_g28 = torch.from_numpy(obs1_c).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
        o1_full[:, :OBS_GLOBAL_DIM].copy_(o1_g28)
        torch.index_select(o0_raw, 1, swap_cols, out=o1_full[:, OBS_GLOBAL_DIM:])

        o0_act = apply_v4_sim2real(o0_raw, s2r)
        o1_act = apply_v4_sim2real(o1_full, s2r)
        tm0_g = m_subj.mask_legacy_action_types(torch.from_numpy(tm0).to(device, non_blocking=True))
        tm1_g = m_opp.mask_legacy_action_types(torch.from_numpy(tm1).to(device, non_blocking=True))
        mi_g = torch.from_numpy(mids).to(device, non_blocking=True)

        at0, ac0, af0, h0 = _act_spatial_stateless(
            m_subj, env, 0, o0_act, tm0_g, mi_g, k0, h0,
            bm64, seeds_i64, step, HEAD_P0_TYPE, HEAD_P0_COARSE, HEAD_P0_FINE, 1.0, sp_t, arange_cache,
        )
        at1, ac1, af1, h1 = _act_spatial_stateless(
            m_opp, env, 1, o1_act, tm1_g, mi_g, k1, h1,
            bm64, seeds_i64, step, HEAD_P1_TYPE, HEAD_P1_COARSE, HEAD_P1_FINE, 1.0, sp_t, arange_cache,
        )

        env.step_spatial_into_bf16(
            at0, ac0, af0, at1, ac1, af1,
            obs0, tm0, None, rew, done, rnd, win,
            obs_p1=obs1_c, type_mask_p1=tm1, coarse_bits_p1=None, map_ids=mids,
        )
        finished |= (done > 0.5) | (rnd > 8)

    assert len(roots) == n_roots, f"Harvested only {len(roots)}/{n_roots} R4-R8 roots vs {opp_name}!"
    rnd_dist = dict(sorted(collections.Counter(rt.round for rt in roots).items()))
    _log(f"[2B-HARVEST] {opp_name:26s}: {len(roots)} R4-R8 roots (rounds={rnd_dist})")
    return roots


def _paired_bootstrap_ci(diffs: np.ndarray, n_resamples: int, boot_seed: int) -> Tuple[float, float, float]:
    arr = np.asarray(diffs, dtype=np.float64)
    mean_v = float(np.mean(arr))
    rng = np.random.default_rng(boot_seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return mean_v, float(lo), float(hi)


def _sign_flip_permutation_p(diffs: np.ndarray, n_perms: int, perm_seed: int) -> float:
    arr = np.asarray(diffs, dtype=np.float64)
    obs = abs(float(np.mean(arr)))
    if obs < 1e-12:
        return 1.0
    rng = np.random.default_rng(perm_seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perms, arr.size))
    perm_means = np.abs((signs * arr[None, :]).mean(axis=1))
    ge = int(np.sum(perm_means >= obs - 1e-12))
    return float((ge + 1) / (n_perms + 1))


def _holm_bonferroni(pvals: Dict[str, float]) -> Dict[str, float]:
    keys = sorted(pvals.keys(), key=lambda k: pvals[k])
    m = len(keys)
    adj: Dict[str, float] = {}
    running_max = 0.0
    for rank, k in enumerate(keys):
        val = min(1.0, pvals[k] * (m - rank))
        running_max = max(running_max, val)
        adj[k] = running_max
    return adj


@torch.no_grad()
def _eval_4arm_crn(
    opp_name: str,
    roots: List[FreeAssetRoot],
    m_subj: SpatialDFAGruPolicy,
    m_opp: SpatialDFAGruPolicy,
    R: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    base_seed: int,
    roots_fh: Any,
    chunk_roots: int = 25,
) -> Dict[str, Any]:
    n_arms = len(PROBE_ARMS)
    s2r = build_v4_sim2real_mask(V4_OBS_DIM, device, amp_dtype)
    bm64 = _make_bit_masks_64(device)
    swap_cols = _make_v4_swap_cols(device)

    per_root_arm_score = np.zeros((len(roots), n_arms), dtype=np.float64)
    per_root_arm_round = np.zeros((len(roots), n_arms), dtype=np.float64)
    per_root_arm_r20 = np.zeros((len(roots), n_arms), dtype=np.float64)
    per_root_arm_upg_fp1 = np.zeros((len(roots), n_arms), dtype=np.float64)
    per_root_arm_sell_farm = np.zeros((len(roots), n_arms), dtype=np.float64)
    per_root_arm_place_farm = np.zeros((len(roots), n_arms), dtype=np.float64)
    per_root_arm_max20 = np.zeros((len(roots), n_arms), dtype=np.float64)

    arm_wins = [0] * n_arms
    arm_draws = [0] * n_arms
    arm_losses = [0] * n_arms
    verified_patch = False

    for ch_start in range(0, len(roots), chunk_roots):
        batch = roots[ch_start : ch_start + chunk_roots]
        B = len(batch)
        G = R * n_arms  # layout: (B, R, n_arms)
        S = B * G

        env = btdb_env.VecOffsideEnv(
            DATA_DIR, S, FRAME_SKIP, MAX_TICKS_PROBE, 0, 0.0, False, [MAP_PATH], 0, True, False, base_seed + ch_start * 31
        )
        sp_tab = torch.from_numpy(env.map_spatial_table()).to(device, dtype=amp_dtype)
        k0 = m_subj.encode_coarse_table(sp_tab).contiguous()
        k1 = m_opp.encode_coarse_table(sp_tab).contiguous()

        # Restore exact patched bytes per (b, r, a)
        for b_i, rt in enumerate(batch):
            for r_i in range(R):
                for a_i, aname in enumerate(PROBE_ARMS):
                    slot = (b_i * R + r_i) * n_arms + a_i
                    env.restore_env_bytes(slot, rt.arm_bytes[aname])

        obs0 = np.empty((S, V4_OBS_DIM), dtype=np.uint16)
        tm0 = np.empty((S, SPATIAL_NUM_TYPES), dtype=np.bool_)
        obs1_c = np.empty((S, OBS_GLOBAL_DIM), dtype=np.uint16)
        tm1 = np.empty((S, SPATIAL_NUM_TYPES), dtype=np.bool_)
        mids = np.empty((S,), dtype=np.int64)
        c_bits_scratch = np.empty((S, SPATIAL_WORDS), dtype=np.int64)
        rew = np.empty((S,), dtype=np.float32)
        done = np.empty((S,), dtype=np.float32)
        rnd = np.empty((S,), dtype=np.int32)
        win = np.empty((S,), dtype=np.int32)

        env.extract_obs_spatial_into_bf16(obs0, tm0, None, obs_p1=obs1_c, type_mask_p1=tm1, map_ids=mids)

        if not verified_patch:
            # Verify all 4 arms on root 0, r=0 via get_env_summary + obs towers!
            s_ctrl = env.get_env_summary(0)
            s_farm = env.get_env_summary(1)
            s_cash = env.get_env_summary(2)
            s_def = env.get_env_summary(3)
            assert abs((s_cash["cash"][0] - s_ctrl["cash"][0]) - 3000.0) < 1.0, f"equal_cash mismatch: {s_cash} vs {s_ctrl}"
            assert abs((s_def["cash"][0] - s_ctrl["cash"][0]) - 10.0) < 1.0, f"equal_defense cash mismatch: {s_def} vs {s_ctrl}"
            assert abs(s_farm["cash"][0] - s_ctrl["cash"][0]) < 1e-3, f"free_2_0_farm altered cash!"
            o_chk = torch.from_numpy(obs0[:4]).view(torch.bfloat16).float()
            tw_chk = o_chk[:, OWN_TOWERS_START:OWN_TOWERS_END].view(4, NUM_TOWER_SLOTS, TOWER_FEAT_DIM)
            f20_cnt = ((tw_chk[..., 0] > 0.5) & (tw_chk[..., 2] > 0.5) & (torch.round(tw_chk[..., 6] * 4.0) >= 2.0)).sum(dim=1)
            j4_cnt = ((tw_chk[..., 0] > 0.5) & (tw_chk[..., 1] > 0.5) & (torch.round(tw_chk[..., 6] * 4.0) >= 4.0)).sum(dim=1)
            assert int(f20_cnt[1] - f20_cnt[0]) == 1, f"free_2_0_farm tower not visible in obs: {f20_cnt.tolist()}"
            assert int(j4_cnt[3] - j4_cnt[0]) == 1, f"equal_defense Juggernaut not visible in obs: {j4_cnt.tolist()}"
            verified_patch = True
            _log(
                f"[2B-VERIFY] {opp_name}: Snapshot injection verified exact "
                f"(+1 2-0 Farm, +$3000 cash, +1 4-1 Jugg +$10 cash; 0 cash drift)."
            )

        h0 = torch.stack([rt.h_p0 for rt in batch], dim=0).unsqueeze(0).to(device, dtype=amp_dtype).repeat_interleave(G, dim=1)
        h1 = torch.stack([rt.h_p1 for rt in batch], dim=0).unsqueeze(0).to(device, dtype=amp_dtype).repeat_interleave(G, dim=1)
        o1_full = torch.empty((S, V4_OBS_DIM), dtype=amp_dtype, device=device)

        gen = torch.Generator(device=device)
        gen.manual_seed(base_seed + ch_start * 1009 + 77)

        ep_done = np.zeros(S, dtype=bool)
        term_score = np.full(S, 0.5, dtype=np.float64)
        term_win = np.zeros(S, dtype=np.int32)
        term_round = np.repeat(np.array([rt.round for rt in batch], dtype=np.int32), G)
        upg_fp1 = np.zeros(S, dtype=np.int32)
        sell_farm = np.zeros(S, dtype=np.int32)
        place_farm = np.zeros(S, dtype=np.int32)
        max20 = torch.zeros((S,), dtype=torch.int32, device=device)

        max_steps = (MAX_TICKS_PROBE // FRAME_SKIP) + 64
        for _step in range(max_steps):
            o0_raw = torch.from_numpy(obs0).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
            o1_g28 = torch.from_numpy(obs1_c).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
            o1_full[:, :OBS_GLOBAL_DIM].copy_(o1_g28)
            torch.index_select(o0_raw, 1, swap_cols, out=o1_full[:, OBS_GLOBAL_DIM:])

            active_np = ~ep_done
            active_g = torch.from_numpy(active_np).to(device, non_blocking=True)
            tw0 = o0_raw[:, OWN_TOWERS_START:OWN_TOWERS_END].view(S, NUM_TOWER_SLOTS, TOWER_FEAT_DIM)
            is_f20 = (tw0[..., 0] > 0.5) & (tw0[..., 2] > 0.5) & (torch.round(tw0[..., 6].float() * 4.0) >= 2.0)
            cur20 = is_f20.sum(dim=1, dtype=torch.int32)
            max20 = torch.where(active_g, torch.maximum(max20, cur20), max20)

            o0_act = apply_v4_sim2real(o0_raw, s2r)
            o1_act = apply_v4_sim2real(o1_full, s2r)
            tm0_g = torch.from_numpy(tm0).to(device, non_blocking=True)
            tm1_g = torch.from_numpy(tm1).to(device, non_blocking=True)
            mi_g = torch.from_numpy(mids).to(device, non_blocking=True)

            # Shared CRN Gumbel noise across all 4 arms per (b, r)!
            g0_t = _gumbel_noise((B, R, 1, SPATIAL_NUM_TYPES), device, gen).expand(B, R, n_arms, SPATIAL_NUM_TYPES).reshape(S, SPATIAL_NUM_TYPES)
            g0_c = _gumbel_noise((B, R, 1, 1200), device, gen).expand(B, R, n_arms, 1200).reshape(S, 1200)
            g0_f = _gumbel_noise((B, R, 1, 64), device, gen).expand(B, R, n_arms, 64).reshape(S, 64)
            g1_t = _gumbel_noise((B, R, 1, SPATIAL_NUM_TYPES), device, gen).expand(B, R, n_arms, SPATIAL_NUM_TYPES).reshape(S, SPATIAL_NUM_TYPES)
            g1_c = _gumbel_noise((B, R, 1, 1200), device, gen).expand(B, R, n_arms, 1200).reshape(S, 1200)
            g1_f = _gumbel_noise((B, R, 1, 64), device, gen).expand(B, R, n_arms, 64).reshape(S, 64)

            at0, ac0, af0, h0 = _act_v4_crn(
                m_subj, env, 0, o0_act, tm0_g, mi_g, k0, h0, bm64, g0_t, g0_c, g0_f, amp_dtype, c_bits_scratch
            )
            at1, ac1, af1, h1 = _act_v4_crn(
                m_opp, env, 1, o1_act, tm1_g, mi_g, k1, h1, bm64, g1_t, g1_c, g1_f, amp_dtype, c_bits_scratch
            )

            act_idx = np.flatnonzero(active_np)
            upg_fp1[act_idx] += (at0[act_idx] == IDX_UPG_FARM_P1).astype(np.int32)
            sell_farm[act_idx] += (at0[act_idx] == IDX_SELL_FARM).astype(np.int32)
            place_farm[act_idx] += (at0[act_idx] == IDX_PLACE_FARM).astype(np.int32)

            env.step_spatial_into_bf16(
                at0, ac0, af0, at1, ac1, af1,
                obs0, tm0, None, rew, done, rnd, win,
                obs_p1=obs1_c, type_mask_p1=tm1, coarse_bits_p1=None, map_ids=mids,
            )

            d_mask = done > 0.5
            if d_mask.any():
                just = d_mask & (~ep_done)
                for idx_d in np.flatnonzero(just):
                    ep_done[idx_d] = True
                    term_round[idx_d] = int(rnd[idx_d])
                    wc = int(win[idx_d])
                    term_win[idx_d] = wc
                    term_score[idx_d] = 1.0 if wc > 0 else (0.0 if wc < 0 else 0.5)
                dg = torch.from_numpy(d_mask).to(device)
                h0[:, dg, :] = 0.0
                h1[:, dg, :] = 0.0
            if ep_done.all():
                break

        sc_3d = term_score.reshape(B, R, n_arms)
        wc_3d = term_win.reshape(B, R, n_arms)
        tr_3d = term_round.reshape(B, R, n_arms)
        uf_3d = upg_fp1.reshape(B, R, n_arms)
        sf_3d = sell_farm.reshape(B, R, n_arms)
        pf_3d = place_farm.reshape(B, R, n_arms)
        m20_3d = max20.cpu().numpy().reshape(B, R, n_arms)

        for b_i, rt in enumerate(batch):
            g_idx = ch_start + b_i
            row = {
                "opponent": opp_name,
                "root_idx": rt.root_idx,
                "seed": rt.seed,
                "round": rt.round,
                "tick": rt.tick,
                "cash": round(rt.cash, 1),
                "eco": round(rt.eco, 1),
                "R": R,
                "arms": {},
            }
            for a_i, aname in enumerate(PROBE_ARMS):
                arm_wins[a_i] += int(np.sum(wc_3d[b_i, :, a_i] > 0))
                arm_draws[a_i] += int(np.sum(wc_3d[b_i, :, a_i] == 0))
                arm_losses[a_i] += int(np.sum(wc_3d[b_i, :, a_i] < 0))
                per_root_arm_score[g_idx, a_i] = float(np.mean(sc_3d[b_i, :, a_i]))
                per_root_arm_round[g_idx, a_i] = float(np.mean(tr_3d[b_i, :, a_i]))
                per_root_arm_r20[g_idx, a_i] = float(np.mean(tr_3d[b_i, :, a_i] >= 20))
                per_root_arm_upg_fp1[g_idx, a_i] = float(np.mean(uf_3d[b_i, :, a_i]))
                per_root_arm_sell_farm[g_idx, a_i] = float(np.mean(sf_3d[b_i, :, a_i]))
                per_root_arm_place_farm[g_idx, a_i] = float(np.mean(pf_3d[b_i, :, a_i]))
                per_root_arm_max20[g_idx, a_i] = float(np.mean(m20_3d[b_i, :, a_i]))
                row["arms"][aname] = {
                    "score": round(per_root_arm_score[g_idx, a_i], 4),
                    "avg_r": round(per_root_arm_round[g_idx, a_i], 2),
                    "upg_farm_p1": round(per_root_arm_upg_fp1[g_idx, a_i], 3),
                    "sell_farm": round(per_root_arm_sell_farm[g_idx, a_i], 3),
                }
            roots_fh.write(json.dumps(row) + "\n")

    arms_out: Dict[str, Any] = {}
    ctrl_scores = per_root_arm_score[:, 0]
    for a_i, aname in enumerate(PROBE_ARMS):
        sc_a = per_root_arm_score[:, a_i]
        wr_m, wr_lo, wr_hi = _paired_bootstrap_ci(sc_a, BOOT_RESAMPLES, base_seed + a_i * 19)
        entry: Dict[str, Any] = {
            "n_roots": len(roots),
            "n_rollouts": len(roots) * R,
            "wins": arm_wins[a_i],
            "draws": arm_draws[a_i],
            "losses": arm_losses[a_i],
            "wdl": f"{arm_wins[a_i]}-{arm_draws[a_i]}-{arm_losses[a_i]}",
            "wr_pct": round(100.0 * wr_m, 2),
            "wr_ci95_lo_pct": round(100.0 * wr_lo, 2),
            "wr_ci95_hi_pct": round(100.0 * wr_hi, 2),
            "avg_round": round(float(np.mean(per_root_arm_round[:, a_i])), 2),
            "r20_pct": round(100.0 * float(np.mean(per_root_arm_r20[:, a_i])), 2),
            "upg_farm_p1": round(float(np.mean(per_root_arm_upg_fp1[:, a_i])), 3),
            "sell_farm": round(float(np.mean(per_root_arm_sell_farm[:, a_i])), 3),
            "place_farm": round(float(np.mean(per_root_arm_place_farm[:, a_i])), 3),
            "max_2_0": round(float(np.mean(per_root_arm_max20[:, a_i])), 3),
        }
        if a_i > 0:
            diffs = sc_a - ctrl_scores
            dm, dlo, dhi = _paired_bootstrap_ci(diffs, BOOT_RESAMPLES, base_seed + 500 + a_i * 29)
            pval = _sign_flip_permutation_p(diffs, PERM_RESAMPLES, base_seed + 900 + a_i * 37)
            entry["delta_wr_pp"] = round(100.0 * dm, 2)
            entry["delta_ci95_lo_pp"] = round(100.0 * dlo, 2)
            entry["delta_ci95_hi_pp"] = round(100.0 * dhi, 2)
            entry["perm_p"] = round(pval, 6)
            entry["roots_pos_neg_tie"] = [
                int(np.sum(diffs > 1e-9)),
                int(np.sum(diffs < -1e-9)),
                int(np.sum(np.abs(diffs) <= 1e-9)),
            ]
        arms_out[aname] = entry
        d_str = (
            f"ΔWR={entry['delta_wr_pp']:+.2f}pp [{entry['delta_ci95_lo_pp']:+.2f}, {entry['delta_ci95_hi_pp']:+.2f}] p={entry['perm_p']:.4f}"
            if a_i > 0 else "baseline"
        )
        _log(
            f"[2B] {opp_name:26s} | {aname:13s}: {entry['wdl']:11s} | {entry['wr_pct']:6.2f}% | "
            f"{d_str:42s} | AvgR={entry['avg_round']:.2f} R20+={entry['r20_pct']:.1f}% UpgFP1={entry['upg_farm_p1']:.3f} SellF={entry['sell_farm']:.3f}"
        )
    return arms_out


def _compute_probe_verdict(probe_results: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    opps = [o["name"] for o in PROBE_OPPONENTS]
    farm_sig_ge10 = [
        o for o in opps
        if probe_results[o]["free_2_0_farm"]["delta_wr_pp"] >= 10.0
        and probe_results[o]["free_2_0_farm"]["delta_ci95_lo_pp"] > 0.0
    ]
    farm_mean = float(np.mean([probe_results[o]["free_2_0_farm"]["delta_wr_pp"] for o in opps]))
    cash_mean = float(np.mean([probe_results[o]["equal_cash"]["delta_wr_pp"] for o in opps]))
    def_mean = float(np.mean([probe_results[o]["equal_defense"]["delta_wr_pp"] for o in opps]))
    def_ge10 = [
        o for o in opps
        if probe_results[o]["equal_defense"]["delta_wr_pp"] >= 10.0
        and probe_results[o]["equal_defense"]["delta_ci95_lo_pp"] > 0.0
    ]
    farm_lt3_all = all(probe_results[o]["free_2_0_farm"]["delta_wr_pp"] < 3.0 for o in opps)
    cash_lt3_all = all(probe_results[o]["equal_cash"]["delta_wr_pp"] < 3.0 for o in opps)

    if len(farm_sig_ge10) >= 2:
        code = "FARMING_WORTH_TARGETING"
        rationale = (
            f"Free 2-0 Farm gained >= +10 pp (CI_lo > 0) on {len(farm_sig_ge10)}/3 opponents ({farm_sig_ge10}); "
            f"mean ΔWR across 3 opponents: free_2_0_farm={farm_mean:+.2f}pp, equal_cash={cash_mean:+.2f}pp, equal_defense={def_mean:+.2f}pp. "
            f"Upgraded farming genuinely converts into wins once the early purchase-cost barrier is crossed."
        )
    elif (farm_mean < 3.0 and cash_mean < 3.0) and (len(def_ge10) >= 2 or def_mean >= 10.0):
        code = "DEFENSE_CONVERSION_PROBLEM (drop UpgFarmP1 gate, focus on defense)"
        rationale = (
            f"Free 2-0 Farm (mean {farm_mean:+.2f}pp) and equal cash (mean {cash_mean:+.2f}pp) both gain < +3 pp, "
            f"while equal-value Lead/Zebra defense (4-1 Juggernaut + $10) gains mean {def_mean:+.2f}pp "
            f"(>= +10pp on {len(def_ge10)}/3 opps: {def_ge10}). "
            f"s2_stage2 cannot convert extra economy into R11-R13 defense; drop UpgFarmP1 gate and focus on defense."
        )
    else:
        code = "NUANCED_MIXED_ECONOMY_VS_DEFENSE"
        rationale = (
            f"Mean ΔWR across 3 opponents: free_2_0_farm={farm_mean:+.2f}pp ({len(farm_sig_ge10)}/3 >= +10pp), "
            f"equal_cash={cash_mean:+.2f}pp, equal_defense={def_mean:+.2f}pp ({len(def_ge10)}/3 >= +10pp). "
            f"All farm <3pp={farm_lt3_all}, all cash <3pp={cash_lt3_all}. Inspect per-opponent table for exact gating."
        )
    return {
        "verdict_code": code,
        "farm_sig_ge10_opps": farm_sig_ge10,
        "def_sig_ge10_opps": def_ge10,
        "mean_delta_pp": {
            "free_2_0_farm": round(farm_mean, 2),
            "equal_cash": round(cash_mean, 2),
            "equal_defense": round(def_mean, 2),
        },
        "rationale": rationale,
    }


def _format_report_md(report: Dict[str, Any]) -> str:
    v = report["part2b_verdict"]
    lines = [
        "# R7 Diagnostic #2 — `v2026.5` Feasibility & 4-Arm CRN Free-Asset Probe",
        "",
        f"- **Timestamp (UTC):** `{report['timestamp_utc']}` | **Git rev:** `{report['git_rev']}`",
        f"- **sim_hash:** `{report['sim_hash']}` (`{report['v4_mask_version']}`)",
        f"- **Part 2B Verdict:** **`{v['verdict_code']}`**",
        f"  - {v['rationale']}",
        "",
        "## Part 2A — `DFAReferenceController` Feasibility on `btdb-sim-v2026.5-parity`",
        "",
        "- Config: `mode=\"outscale\"`, `close_round=20`, `wait1_only=True`, `oracle_ptr`, `400` mirrored games/cell (seeds `103201..103400`), paired-by-seed bootstrap 95% CIs.",
        "",
        "| Opponent | W-D-L | DFA WR% [95% CI] | P0 / P1 WR% | AvgR | R20+% | UpgFarmP1/g | Max 2-0+/g | SMFC/g | GZ/g |",
        "| :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for opp in FEAS_OPPONENTS:
        nm = opp["name"]
        r = report["part2a_feasibility"][nm]
        lines.append(
            f"| `{nm}` | {r['wdl']} | **{r['wr_pct']:.2f}%** [{r['ci95_lo_pct']:.1f}, {r['ci95_hi_pct']:.1f}] | "
            f"{r['p0_wr_pct']:.1f}% / {r['p1_wr_pct']:.1f}% | {r['avg_round']:.2f} | {r['r20_pct']:.1f}% | "
            f"{r['upg_farm_p1']:.2f} | {r['max_plantation']:.2f} | {r['smfc_acts']:.2f} | {r['gz_acts']:.2f} |"
        )

    lines += [
        "",
        "### Part 2A Loss Forensics",
        "",
    ]
    for opp in FEAS_OPPONENTS:
        nm = opp["name"]
        lf = report["part2a_feasibility"][nm]["loss_forensics"]
        lines.append(
            f"- **`{nm}` ({lf['n_losses']} losses):** death_rounds=`{lf['death_round_hist']}`, "
            f"sent_max_layer=`{lf['sent_max_layer_hist']}`, camo=`{lf['sent_camo_pct']}%`, regrow=`{lf['sent_regrow_pct']}%`, "
            f"mean_cash=`${lf['mean_cash_at_death']:,.0f}`, mean_NW=`${lf['mean_nw_at_death']:,.0f}`"
        )

    lines += [
        "",
        "## Part 2B — 4-Arm CRN Free-Asset Probe on `s2_stage2_unlocked`",
        "",
        f"- **Roots:** `{PROBE_N_ROOTS}` R4–R8 roots/opponent × `R={PROBE_R}` paired CRN rollouts/root = `{PROBE_N_ROOTS * PROBE_R}` rollouts/arm (`{PROBE_N_ROOTS * PROBE_R * 4}` rollouts/opponent).",
        "- **Exact `$3,000` Value Parity (`v2026.5` `data/towers.toml`):**",
        "  - `free_2_0_farm`: 1 free `2-0` Banana Plantation (`$1,100 + $400 + $1,500 = $3,000.0`) at top legal `farm_pack` oracle spot (zero cash spent).",
        "  - `equal_cash`: `+$3,000.0` free cash.",
        "  - `equal_defense`: 1 free `4-1` Juggernaut (`$200 + $90 + $160 + $500 + $1,900 + $140 = $2,990.0` in `v2026.5`; 100 pierce, Camo + Lead + Zebra + Ceramic) at top legal `dart_jugg` oracle spot + `+$10.0` cash = exact `$3,000.0`.",
        "- **Holm-Bonferroni:** applied across all `9` arm-vs-control two-sided sign-flip permutation p-values (`10,000` permutations).",
        "",
        "| Opponent | Arm | W-D-L | WR% [95% CI] | Paired ΔWR [95% CI] | perm p | Holm p | AvgR | R20+% | UpgFP1/g | SellFarm/g | Max2-0+/g |",
        "| :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for opp in PROBE_OPPONENTS:
        onm = opp["name"]
        for anm in PROBE_ARMS:
            e = report["part2b_free_asset"][onm][anm]
            if anm == "control":
                d_col = "— (baseline)"
                p_col = "—"
                h_col = "—"
            else:
                d_col = f"**{e['delta_wr_pp']:+.2f}pp** [{e['delta_ci95_lo_pp']:+.2f}, {e['delta_ci95_hi_pp']:+.2f}]"
                p_col = f"{e['perm_p']:.4f}"
                h_col = f"{e['holm_p']:.4f}"
            lines.append(
                f"| `{onm}` | `{anm}` | {e['wdl']} | {e['wr_pct']:.2f}% [{e['wr_ci95_lo_pct']:.1f}, {e['wr_ci95_hi_pct']:.1f}] | "
                f"{d_col} | {p_col} | {h_col} | {e['avg_round']:.2f} | {e['r20_pct']:.1f}% | "
                f"{e['upg_farm_p1']:.3f} | {e['sell_farm']:.3f} | {e['max_2_0']:.2f} |"
            )

    lines += [
        "",
        "### Part 2B Pooled Mean ΔWR Across 3 Opponents",
        "",
        f"- `free_2_0_farm`: **{v['mean_delta_pp']['free_2_0_farm']:+.2f} pp** (opps >= +10pp & CI_lo > 0: `{v['farm_sig_ge10_opps']}`)",
        f"- `equal_cash`: **{v['mean_delta_pp']['equal_cash']:+.2f} pp**",
        f"- `equal_defense`: **{v['mean_delta_pp']['equal_defense']:+.2f} pp** (opps >= +10pp & CI_lo > 0: `{v['def_sig_ge10_opps']}`)",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="R7 Diagnostic #2: v2026.5 Feasibility + 4-Arm CRN Free-Asset Probe")
    ap.add_argument("--n-roots", type=int, default=PROBE_N_ROOTS)
    ap.add_argument("--R", type=int, default=PROBE_R)
    ap.add_argument("--feas-seeds", type=int, default=FEAS_N_SEEDS)
    args = ap.parse_args()

    t0 = time.perf_counter()
    env_info = _verify_env_v2026_5()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    _log(f"START | sim_hash={env_info['sim_hash']} | device={device}")

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    feas_results: Dict[str, Any] = {}
    with open(LOG_DIR / "feasibility_games.jsonl", "w", encoding="utf-8") as gfh:
        for idx, opp in enumerate(FEAS_OPPONENTS):
            feas_results[opp["name"]] = _eval_dfa_vs_v4_mirrored(
                opp_name=opp["name"],
                v4_ckpt_path=opp["path"],
                expected_hash=opp["expected_hash"],
                seed_base=FEAS_SEED_BASE,
                n_seeds=args.feas_seeds,
                batch_size=FEAS_BATCH,
                device=device,
                amp_dtype=amp_dtype,
                games_fh=gfh,
                boot_seed=20267200 + idx * 17,
            )

    # Part 2B: compute map-agnostic oracle spots once
    oracle = btdb_env.compute_placement_oracle(
        map_path=MAP_PATH, data_dir=DATA_DIR, grid_step=8.0, top_k=64, min_dist_px=24.0
    )
    farm_xy_cand = np.asarray(oracle["farm_pack"]["top_k"], dtype=np.float32)[:, :2]
    jugg_xy_cand = np.asarray(oracle["dart_jugg"]["top_k"], dtype=np.float32)[:, :2]

    _verify_ckpt(SUBJECT_CKPT, EXPECTED_SIM_HASH)
    m_subj, _ = load_spatial_model(
        str(SUBJECT_CKPT), device, expected_sim_hash=EXPECTED_SIM_HASH, allow_hash_mismatch=False, for_training=False
    )
    m_subj = m_subj.to(device=device, dtype=amp_dtype).eval()
    if device.type == "cuda":
        m_subj.gru.flatten_parameters()

    probe_results: Dict[str, Dict[str, Any]] = {}
    all_pvals: Dict[str, float] = {}
    with open(LOG_DIR / "free_asset_roots.jsonl", "w", encoding="utf-8") as rfh:
        for idx, opp in enumerate(PROBE_OPPONENTS):
            onm = opp["name"]
            _verify_ckpt(opp["path"], opp["expected_hash"])
            m_opp, _ = load_spatial_model(
                str(opp["path"]),
                device,
                expected_sim_hash=EXPECTED_SIM_HASH,
                allow_hash_mismatch=(opp["expected_hash"] != EXPECTED_SIM_HASH),
                for_training=False,
            )
            m_opp = m_opp.to(device=device, dtype=amp_dtype).eval()
            if device.type == "cuda":
                m_opp.gru.flatten_parameters()

            roots = _harvest_r4_r8_roots(
                opp_name=onm,
                m_subj=m_subj,
                m_opp=m_opp,
                n_roots=args.n_roots,
                seed_base=PROBE_SEED_BASE + idx * 200,
                farm_xy_cand=farm_xy_cand,
                jugg_xy_cand=jugg_xy_cand,
                device=device,
                amp_dtype=amp_dtype,
            )
            arms_res = _eval_4arm_crn(
                opp_name=onm,
                roots=roots,
                m_subj=m_subj,
                m_opp=m_opp,
                R=args.R,
                device=device,
                amp_dtype=amp_dtype,
                base_seed=20267300 + idx * 1000,
                roots_fh=rfh,
            )
            probe_results[onm] = arms_res
            for anm in PROBE_ARMS[1:]:
                all_pvals[f"{onm}::{anm}"] = float(arms_res[anm]["perm_p"])

    holm_adj = _holm_bonferroni(all_pvals)
    for k, hp in holm_adj.items():
        onm, anm = k.split("::")
        probe_results[onm][anm]["holm_p"] = round(float(hp), 6)

    verdict = _compute_probe_verdict(probe_results)
    report = {
        "diagnostic": "diag2_feasibility_free_asset",
        "timestamp_utc": _utc_now(),
        "git_rev": git_short_rev(),
        "sim_hash": env_info["sim_hash"],
        "sim_physics_version": env_info["sim_physics_version"],
        "v4_mask_version": env_info["v4_mask_version"],
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "part2a_seed_range": [FEAS_SEED_BASE, FEAS_SEED_BASE + args.feas_seeds - 1],
        "part2a_feasibility": feas_results,
        "part2b_config": {"subject": str(SUBJECT_CKPT), "n_roots": args.n_roots, "R": args.R, "arms": list(PROBE_ARMS)},
        "part2b_free_asset": probe_results,
        "part2b_verdict": verdict,
    }
    out_json = LOG_DIR / "feasibility_free_asset_report.json"
    out_md = LOG_DIR / "feasibility_free_asset_report.md"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md = _format_report_md(report)
    out_md.write_text(md, encoding="utf-8")
    _log(f"COMPLETE in {(time.perf_counter()-t0)/60.0:.2f} min | VERDICT: {verdict['verdict_code']}")
    print("\n" + md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
