"""
Phase 1 — Fast Multi-Map Reverse-Curriculum Snapshot Harvester (`scripts/harvest_farm_ladder_archives.py`).

Harvests 3 authentic, episode-split Reverse-Curriculum buckets across the zero-leakage
training map pool (`offside`, `battle_sands`, `water_hazard`, `roadblock`, `concrete_alley`,
`lily_pads`, `interchange` — strictly ZERO overlap with Part A4's 9 OOD eval maps):

  - Bucket A (`bucket_a_r5_7_20`, R5-R7, 2-0 Plantation live):
      P0 has >= 1 2-0+ Farm, cash in [$400, $1,200], round in [5, 7].
  - Bucket B (`bucket_b_r3_4_10`, R3-R4, 1-0 Farm live):
      P0 has >= 1 1-0 Farm (0 2-0+ Farms), cash in [$1,050, $1,350], round in [3, 4]
      (5-8s cash runway BEFORE $1,500 2-0 Plantation so --fork-burnin 4 never masks it!).
  - Bucket C (`bucket_c_r1_2_00`, R1-R2, 0-0 Farm live):
      P0 has >= 1 0-0 Farm (0 1-0+ Farms), cash in [$100, $250], round in [1, 2]
      (5-8s cash runway BEFORE $400 1-0 Farm so --fork-burnin 4 never masks it!).

Uses native Rust `mode=26` (`DfaReferenceBot`) mirrors and optional V5 neural opponents
(`--opp-ckpts`, e.g. `v5_psro_g4_s1`, `v5_psro_g4_s2` via `step_mixed_v4_v5_into_bf16`),
balanced 50% Offside + 50% zero-leakage OOD training maps, with strict source-episode
splitting (`train` vs `val`) and exact `BTDBARCHv1` `.btdbarch` output.

Usage:
  .venv/Scripts/python.exe scripts/harvest_farm_ladder_archives.py ^
      --out-dir data/fork_archives/farm_ladder_v1 ^
      --target-per-bucket 1000 ^
      --opp-ckpts checkpoints_v5_nash_psro_r8/v5_psro_g4_s1/latest.pt checkpoints_v5_nash_psro_r8/v5_psro_g4_s2/latest.pt
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.build_fork_archive import load_fork_archive, save_fork_archive

# Zero-leakage training map pool (50% Offside + 50% across 6 OOD training maps)
OFFSIDE_MAP: str = "data/maps/offside.toml"
ZERO_LEAKAGE_OOD_TRAIN_MAPS: Tuple[str, ...] = (
    "data/maps/battle_sands.toml",
    "data/maps/water_hazard.toml",
    "data/maps/roadblock.toml",
    "data/maps/concrete_alley.toml",
    "data/maps/lily_pads.toml",
    "data/maps/interchange.toml",
)
ALL_TRAIN_MAPS: Tuple[str, ...] = (OFFSIDE_MAP,) + ZERO_LEAKAGE_OOD_TRAIN_MAPS

# Part A4's 9 held-out OOD eval maps (STRICTLY FORBIDDEN from harvesting/training!)
FORBIDDEN_OOD_EVAL_MAPS: FrozenSet[str] = frozenset(
    {
        "indoor_pools",
        "off_piste",
        "zen_garden",
        "mountain_pass",
        "hydro_dam",
        "shipwreck",
        "yin_yang",
        "battle_river",
        "bloon_circles",
    }
)

BUCKET_NAMES: Tuple[str, ...] = (
    "bucket_a_r5_7_20",
    "bucket_b_r3_4_10",
    "bucket_c_r1_2_00",
)

OWN_TOWERS_START = 220
OWN_TOWERS_END = 508
NUM_TOWER_SLOTS = 24
TOWER_FEAT_DIM = 12


def assert_zero_leakage_maps(map_paths: Sequence[str]) -> None:
    """Hard guard ensuring zero overlap with Part A4's 9 held-out OOD eval maps."""
    leaked = []
    for mp in map_paths:
        slug = Path(mp).stem.strip().lower()
        if slug in FORBIDDEN_OOD_EVAL_MAPS:
            leaked.append(mp)
    if leaked:
        raise ValueError(
            f"ZERO-LEAKAGE VIOLATION: forbidden OOD eval map(s) found in harvest pool: {leaked} "
            f"(forbidden set: {sorted(FORBIDDEN_OOD_EVAL_MAPS)})"
        )


def decode_bf16_obs_to_f32(obs_u16: np.ndarray) -> np.ndarray:
    """Zero-dependency uint16-bf16 -> float32 view conversion."""
    return (obs_u16.astype(np.uint32) << 16).view(np.float32)


def extract_p0_farm_state(obs_row_f32: np.ndarray) -> Dict[str, Any]:
    """Extracts P0 cash, round, and Farm tier counts (0-0, 1-0, 2-0+) from obs vector."""
    round_i = int(round(float(obs_row_f32[0]) * 40.0))
    cash = float(math.expm1(max(0.0, float(obs_row_f32[7])) * 12.0))
    tw = obs_row_f32[OWN_TOWERS_START:OWN_TOWERS_END].reshape(NUM_TOWER_SLOTS, TOWER_FEAT_DIM)
    present = tw[:, 0] > 0.5
    is_farm = present & (tw[:, 2] > 0.5)
    p1 = np.rint(tw[:, 6] * 4.0).astype(np.int32)
    n_00 = int(np.sum(is_farm & (p1 == 0)))
    n_10 = int(np.sum(is_farm & (p1 == 1)))
    n_20_plus = int(np.sum(is_farm & (p1 >= 2)))
    return {
        "round": round_i,
        "cash": cash,
        "n_farms": int(np.sum(is_farm)),
        "n_farm_00": n_00,
        "n_farm_10": n_10,
        "n_farm_20_plus": n_20_plus,
    }


def classify_farm_ladder_bucket(obs_row_f32: np.ndarray, round_override: Optional[int] = None) -> Tuple[Optional[str], Dict[str, Any]]:
    """
    Classifies a P0 observation row into one of the 3 Reverse-Curriculum Farm Ladder buckets:
      - `bucket_a_r5_7_20`: R5-R7, >= 1 2-0+ Farm, cash in [$400, $1,200]
      - `bucket_b_r3_4_10`: R3-R4, >= 1 1-0 Farm, 0 2-0+ Farms, cash in [$1,050, $1,350]
      - `bucket_c_r1_2_00`: R1-R2, >= 1 0-0 Farm, 0 1-0+ Farms, cash in [$100, $250]
    """
    st = extract_p0_farm_state(obs_row_f32)
    r = int(round_override) if round_override is not None else int(st["round"])
    st["round"] = r
    cash = float(st["cash"])
    n00 = int(st["n_farm_00"])
    n10 = int(st["n_farm_10"])
    n20 = int(st["n_farm_20_plus"])

    if 5 <= r <= 7 and n20 >= 1 and 400.0 <= cash <= 1200.0:
        return "bucket_a_r5_7_20", st
    if 3 <= r <= 5 and n10 >= 1 and n20 == 0 and 1050.0 <= cash <= 1350.0:
        return "bucket_b_r3_4_10", st
    if 1 <= r <= 2 and n00 >= 1 and n10 == 0 and n20 == 0 and 100.0 <= cash <= 250.0:
        return "bucket_c_r1_2_00", st
    return None, st


def _query_p0_farm_bot_actions(env: Any, prefer_dfa_ref: bool = True, alt_profarm: bool = False):
    """Queries native Rust farming bot on P0, using `use_dfa_ref=True` if supported, else Grandmaster/ProFarm."""
    if prefer_dfa_ref:
        try:
            return env.expert_greedy_spatial_actions(use_dfa_ref=True)
        except TypeError:
            pass
    if alt_profarm:
        return env.expert_greedy_spatial_actions(use_profarm=True, use_grandmaster=False)
    return env.expert_greedy_spatial_actions(use_profarm=False, use_grandmaster=True)


def _harvest_bot_mirror_pool(
    *,
    data_dir: str,
    map_paths: List[str],
    p1_mode: int,
    source_label: str,
    targets: Dict[str, int],
    n_envs: int,
    max_steps: int,
    frame_skip: int,
    max_ticks: int,
    seed: int,
    episode_id_start: int,
    prefer_dfa_ref: bool = True,
    alt_profarm: bool = False,
    per_map_targets: Optional[Dict[str, Dict[str, int]]] = None,
) -> Tuple[Dict[str, List[Dict[str, Any]]], int]:
    """
    Runs fast native Rust batched games (P0 farming bot vs P1 `p1_mode`, e.g. `mode=26` DfaReferenceBot)
    and captures at most 1 snapshot per `(episode_id, bucket)` with per-map balancing.
    """
    import btdb_env

    n_maps = len(map_paths)
    map_slugs = [Path(m).stem for m in map_paths]
    per_map_caps: Dict[str, Dict[str, int]] = {}
    for bname in BUCKET_NAMES:
        if per_map_targets is not None and bname in per_map_targets:
            per_map_caps[bname] = {ms: max(0, int(per_map_targets[bname].get(ms, 0))) for ms in map_slugs}
        else:
            t_b = max(0, int(targets.get(bname, 0)))
            base_q = t_b // max(n_maps, 1)
            rem_q = t_b % max(n_maps, 1)
            per_map_caps[bname] = {
                map_slugs[m_i]: base_q + (1 if m_i < rem_q else 0)
                for m_i in range(n_maps)
            }

    # Build env (graceful fallback if p1_mode=26 is not yet compiled in btdb_env)
    eff_mode = int(p1_mode)
    try:
        env = btdb_env.VecOffsideEnv(
            data_dir, n_envs, frame_skip, max_ticks, eff_mode, 0.0, False, map_paths, 0, True, False, int(seed)
        )
    except Exception as exc:
        if eff_mode == 26:
            print(
                f"[WARN][HARVEST] mode=26 (DfaReferenceBot) unavailable ({exc}); falling back to mode=21 (Grandmaster).",
                file=sys.stderr,
                flush=True,
            )
            eff_mode = 21
            env = btdb_env.VecOffsideEnv(
                data_dir, n_envs, frame_skip, max_ticks, eff_mode, 0.0, False, map_paths, 0, True, False, int(seed)
            )
        else:
            raise

    obs_dim = int(btdb_env.V4_OBS_DIM)
    num_types = int(btdb_env.SPATIAL_NUM_TYPES)
    obs0 = np.empty((n_envs, obs_dim), dtype=np.uint16)
    tm0 = np.empty((n_envs, num_types), dtype=np.bool_)
    rew = np.empty((n_envs,), dtype=np.float32)
    done = np.empty((n_envs,), dtype=np.float32)
    rnd = np.empty((n_envs,), dtype=np.int32)
    win = np.empty((n_envs,), dtype=np.int32)
    mids = np.zeros((n_envs,), dtype=np.int64)

    env.reset_spatial_into_bf16(obs0, tm0, map_ids=mids)

    next_ep_id = int(episode_id_start)
    ep_ids = np.arange(next_ep_id, next_ep_id + n_envs, dtype=np.int64)
    next_ep_id += n_envs
    captured_ep_buckets: List[set] = [set() for _ in range(n_envs)]

    out_records: Dict[str, List[Dict[str, Any]]] = {b: [] for b in BUCKET_NAMES}
    map_bucket_counts: Dict[str, Counter] = {b: Counter() for b in BUCKET_NAMES}

    def _all_done() -> bool:
        return all(len(out_records[b]) >= int(targets.get(b, 0)) for b in BUCKET_NAMES)

    for step in range(int(max_steps)):
        if _all_done():
            break

        obs_f32 = decode_bf16_obs_to_f32(obs0)
        for i in range(n_envs):
            r_now = int(rnd[i]) if step > 0 else int(round(float(obs_f32[i, 0]) * 40.0))
            if r_now < 1 or r_now > 7:
                continue
            bname, st = classify_farm_ladder_bucket(obs_f32[i], round_override=r_now)
            if bname is None or bname in captured_ep_buckets[i]:
                continue
            if len(out_records[bname]) >= int(targets.get(bname, 0)):
                continue
            mslug = map_slugs[int(mids[i]) % n_maps]
            if map_bucket_counts[bname][mslug] >= per_map_caps[bname][mslug]:
                continue
            snap = env.snapshot_env(i)
            out_records[bname].append(
                {
                    "bytes": bytes(snap.to_bytes()),
                    "round": int(snap.round),
                    "source": f"{source_label}:{mslug}",
                    "episode_id": int(ep_ids[i]),
                    "map_slug": mslug,
                    "cash": round(float(st["cash"]), 1),
                    "n_farms": int(st["n_farms"]),
                    "n_farm_00": int(st["n_farm_00"]),
                    "n_farm_10": int(st["n_farm_10"]),
                    "n_farm_20_plus": int(st["n_farm_20_plus"]),
                }
            )
            map_bucket_counts[bname][mslug] += 1
            captured_ep_buckets[i].add(bname)

        at, ac, af, _fm = _query_p0_farm_bot_actions(env, prefer_dfa_ref=prefer_dfa_ref, alt_profarm=alt_profarm)
        env.step_spatial_into_bf16(at, ac, af, None, None, None, obs0, tm0, None, rew, done, rnd, win, map_ids=mids)

        d_mask = done > 0.5
        if d_mask.any():
            for i in np.flatnonzero(d_mask):
                ep_ids[i] = next_ep_id
                next_ep_id += 1
                captured_ep_buckets[i].clear()

        # Fast-forward reset slots once past R8 so we don't waste cycles in R9-R30!
        if step > 0 and (step % 40 == 0) and int(rnd.min()) >= 8:
            env.reset_spatial_into_bf16(obs0, tm0, map_ids=mids)
            for i in range(n_envs):
                ep_ids[i] = next_ep_id
                next_ep_id += 1
                captured_ep_buckets[i].clear()

    return out_records, next_ep_id


def _harvest_bot_vs_v5_opp_pool(
    *,
    opp_ckpt: Path,
    data_dir: str,
    map_paths: List[str],
    source_label: str,
    targets: Dict[str, int],
    n_envs: int,
    max_steps: int,
    frame_skip: int,
    max_ticks: int,
    seed: int,
    episode_id_start: int,
    sim2real: bool = True,
    allow_hash_mismatch: bool = True,
    prefer_dfa_ref: bool = True,
) -> Tuple[Dict[str, List[Dict[str, Any]]], int]:
    """
    Runs P0 farming bot (`DfaReferenceBot` / `Grandmaster`) vs P1 V5 neural checkpoint
    (`v5_psro_g4_s1`/`g4_s2`) via `step_mixed_v4_v5_into_bf16` to capture authentic
    Farm Ladder states under live neural rush pressure!
    """
    import torch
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
        load_v5_model,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    sim_h = str(btdb_env.sim_hash(data_dir, map_paths))
    model, ckpt = load_v5_model(
        str(opp_ckpt),
        device,
        expected_sim_hash=sim_h,
        allow_hash_mismatch=allow_hash_mismatch,
    )
    model = model.to(device=device, dtype=amp_dtype).eval()
    place_mode = model.spatial_arch
    forbid_farm = bool(ckpt.get("forbid_farm", False))
    disable_reserve = bool(ckpt.get("disable_reserve", False))
    wait1_only = bool(ckpt.get("wait1_only", False))

    n_maps = len(map_paths)
    map_slugs = [Path(m).stem for m in map_paths]
    per_map_caps: Dict[str, Dict[str, int]] = {}
    for bname in BUCKET_NAMES:
        t_b = max(0, int(targets.get(bname, 0)))
        base_q = t_b // max(n_maps, 1)
        rem_q = t_b % max(n_maps, 1)
        per_map_caps[bname] = {
            map_slugs[m_i]: base_q + (1 if m_i < rem_q else 0)
            for m_i in range(n_maps)
        }

    env = btdb_env.VecOffsideEnv(
        data_dir, n_envs, frame_skip, max_ticks, 0, 0.0, False, map_paths, 0, True, False, int(seed)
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
        cf_np, cxy_np = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
        oracle_keys = model.encode_oracle_static_keys(torch.from_numpy(cf_np).to(device, dtype=amp_dtype)) if place_mode == "oracle_ptr" else None
        cand_xy_g = torch.from_numpy(cxy_np).to(device, dtype=torch.float32) if place_mode == "oracle_ptr" else None
        static_grid = model.build_static_map_grid(torch.from_numpy(env.map_spatial_table()).to(device, dtype=amp_dtype)) if place_mode != "oracle_ptr" else None

    obs0 = np.empty((n_envs, V5_OBS_DIM), dtype=np.uint16)
    tm0 = np.empty((n_envs, V5_NUM_TYPES), dtype=np.bool_)
    pm0 = np.empty((n_envs, V5_NUM_PTR_TYPES), dtype=np.uint32)
    obs1 = np.empty((n_envs, V5_OBS_DIM), dtype=np.uint16)
    tm1 = np.empty((n_envs, V5_NUM_TYPES), dtype=np.bool_)
    pm1 = np.empty((n_envs, V5_NUM_PTR_TYPES), dtype=np.uint32)
    cand0 = np.empty((n_envs, 3, 2), dtype=np.uint64) if place_mode == "oracle_ptr" else None
    cand1 = np.empty((n_envs, 3, 2), dtype=np.uint64) if place_mode == "oracle_ptr" else None
    cb0 = np.empty((n_envs, 3, int(btdb_env.SPATIAL_WORDS)), dtype=np.uint64) if place_mode != "oracle_ptr" else None
    cb1 = np.empty((n_envs, 3, int(btdb_env.SPATIAL_WORDS)), dtype=np.uint64) if place_mode != "oracle_ptr" else None
    rew = np.empty((n_envs,), dtype=np.float32)
    done = np.empty((n_envs,), dtype=np.float32)
    rnd = np.empty((n_envs,), dtype=np.int32)
    win = np.empty((n_envs,), dtype=np.int32)
    aw0 = np.ones((n_envs,), dtype=np.uint8)
    aw1 = np.ones((n_envs,), dtype=np.uint8)
    mids = np.zeros((n_envs,), dtype=np.int64)

    env.reset_v5_into_bf16(
        obs0, tm0, pm0,
        place_mode=place_mode,
        cand_bits_p0=cand0, coarse_bits_p0=cb0,
        obs_p1=obs1, type_mask_p1=tm1, ptr_mask_p1=pm1,
        cand_bits_p1=cand1, coarse_bits_p1=cb1,
        map_ids=mids,
    )
    h1 = model.init_hidden(n_envs, device, dtype=amp_dtype)

    next_ep_id = int(episode_id_start)
    ep_ids = np.arange(next_ep_id, next_ep_id + n_envs, dtype=np.int64)
    next_ep_id += n_envs
    captured_ep_buckets: List[set] = [set() for _ in range(n_envs)]
    out_records: Dict[str, List[Dict[str, Any]]] = {b: [] for b in BUCKET_NAMES}
    map_bucket_counts: Dict[str, Counter] = {b: Counter() for b in BUCKET_NAMES}

    def _all_done() -> bool:
        return all(len(out_records[b]) >= int(targets.get(b, 0)) for b in BUCKET_NAMES)

    with torch.no_grad():
        for step in range(int(max_steps)):
            if _all_done():
                break

            obs_f32 = decode_bf16_obs_to_f32(obs0)
            for i in range(n_envs):
                r_now = int(rnd[i]) if step > 0 else int(round(float(obs_f32[i, 0]) * 40.0))
                if r_now < 1 or r_now > 7:
                    continue
                bname, st = classify_farm_ladder_bucket(obs_f32[i], round_override=r_now)
                if bname is None or bname in captured_ep_buckets[i]:
                    continue
                if len(out_records[bname]) >= int(targets.get(bname, 0)):
                    continue
                mslug = map_slugs[int(mids[i]) % n_maps]
                if map_bucket_counts[bname][mslug] >= per_map_caps[bname][mslug]:
                    continue
                snap = env.snapshot_env(i)
                out_records[bname].append(
                    {
                        "bytes": bytes(snap.to_bytes()),
                        "round": int(snap.round),
                        "source": f"{source_label}:{mslug}",
                        "episode_id": int(ep_ids[i]),
                        "map_slug": mslug,
                        "cash": round(float(st["cash"]), 1),
                        "n_farms": int(st["n_farms"]),
                        "n_farm_00": int(st["n_farm_00"]),
                        "n_farm_10": int(st["n_farm_10"]),
                        "n_farm_20_plus": int(st["n_farm_20_plus"]),
                    }
                )
                map_bucket_counts[bname][mslug] += 1
                captured_ep_buckets[i].add(bname)

            at0, ac0, af0, _ = _query_p0_farm_bot_actions(env, prefer_dfa_ref=prefer_dfa_ref)

            o1_priv = torch.from_numpy(obs1).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
            o1_act = apply_sim2real_obs_mask(o1_priv, s2r_mask)
            tm1_g = torch.from_numpy(tm1).to(device, non_blocking=True)
            if forbid_farm:
                tm1_g[:, 4] = False
                tm1_g[:, 21] = False
            pm1_g = torch.from_numpy(pm1.view(np.int32)).to(device, non_blocking=True)
            pb1_src = cand1 if place_mode == "oracle_ptr" else cb1
            pb1_g = torch.from_numpy(pb1_src.view(np.int64)).to(device, non_blocking=True)
            mi_g = torch.from_numpy(mids).to(device, non_blocking=True)
            aw1_g = torch.from_numpy(aw1 > 0).to(device, non_blocking=True)

            out1 = act_v5_batch(
                model=model, env=env, player_idx=1, env_indices_np=None,
                obs_actor_gpu=o1_act, obs_priv_gpu=None,
                tmask_gpu=tm1_g, pmask_gpu=pm1_g, place_bits_gpu=pb1_g, map_ids_gpu=mi_g,
                awake_mask_gpu=aw1_g, h=h1, hc=None,
                bit_masks_64=bit_masks_64, bit_masks_24=bit_masks_24, bit_masks_16=bit_masks_16,
                oracle_static_keys=oracle_keys, oracle_cand_xy=cand_xy_g, static_map_grid=static_grid,
                greedy=False, compute_logp=False, amp_dtype=amp_dtype,
            )
            h1 = out1["h"]

            env.step_mixed_v4_v5_into_bf16(
                False, True,
                at0, ac0, af0,
                out1["at_np"], out1["arg1_np"], out1["arg2_np"],
                obs0, tm0, pm0,
                obs1, tm1, pm1,
                rew, done, rnd, win,
                aw0, aw1,
                place_mode=place_mode,
                cand_bits_p0=cand0, cand_bits_p1=cand1,
                coarse_bits_p0=cb0, coarse_bits_p1=cb1,
                map_ids=mids,
            )

            d_mask = done > 0.5
            if d_mask.any():
                h1[:, torch.from_numpy(d_mask).to(device), :] = 0.0
                for i in np.flatnonzero(d_mask):
                    ep_ids[i] = next_ep_id
                    next_ep_id += 1
                    captured_ep_buckets[i].clear()

            if step > 0 and (step % 40 == 0) and int(rnd.min()) >= 8:
                env.reset_v5_into_bf16(
                    obs0, tm0, pm0,
                    place_mode=place_mode,
                    cand_bits_p0=cand0, coarse_bits_p0=cb0,
                    obs_p1=obs1, type_mask_p1=tm1, ptr_mask_p1=pm1,
                    cand_bits_p1=cand1, coarse_bits_p1=cb1,
                    map_ids=mids,
                )
                h1.zero_()
                for i in range(n_envs):
                    ep_ids[i] = next_ep_id
                    next_ep_id += 1
                    captured_ep_buckets[i].clear()

    return out_records, next_ep_id


def episode_split_records(
    records_by_bucket: Dict[str, List[Dict[str, Any]]],
    val_frac: float,
    seed: int,
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, List[Dict[str, Any]]]]:
    """
    Strictly partitions harvested snapshots by source `episode_id` so ZERO episodes
    overlap between train and val archives across ALL buckets.
    """
    all_ep_ids = sorted(
        {int(r["episode_id"]) for recs in records_by_bucket.values() for r in recs}
    )
    rng = np.random.default_rng(int(seed))
    perm_eps = [all_ep_ids[int(i)] for i in rng.permutation(len(all_ep_ids))]
    n_val_eps = int(round(len(perm_eps) * max(0.0, min(0.5, float(val_frac)))))
    val_ep_set = set(perm_eps[:n_val_eps])

    train_out: Dict[str, List[Dict[str, Any]]] = {b: [] for b in BUCKET_NAMES}
    val_out: Dict[str, List[Dict[str, Any]]] = {b: [] for b in BUCKET_NAMES}
    for b in BUCKET_NAMES:
        for r in records_by_bucket.get(b, []):
            if int(r["episode_id"]) in val_ep_set:
                val_out[b].append(r)
            else:
                train_out[b].append(r)
        # Shuffle within split
        if train_out[b]:
            p_tr = rng.permutation(len(train_out[b]))
            train_out[b] = [train_out[b][int(i)] for i in p_tr]
        if val_out[b]:
            p_va = rng.permutation(len(val_out[b]))
            val_out[b] = [val_out[b][int(i)] for i in p_va]
    return train_out, val_out


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Harvest 3 episode-split Reverse-Curriculum Farm Ladder .btdbarch archives (50% Offside + 50% zero-leakage OOD train maps)."
    )
    p.add_argument("--out-dir", default="data/fork_archives/farm_ladder_v1")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--target-per-bucket", type=int, default=1000, help="Total snapshots per bucket before train/val split (default: 1000)")
    p.add_argument("--val-frac", type=float, default=0.10, help="Episode-level validation holdout fraction (default: 0.10)")
    p.add_argument("--p1-mode", type=int, default=26, help="Native Rust opponent mode for mirror harvesting (default: 26 = DfaReferenceBot)")
    p.add_argument("--opp-ckpts", nargs="*", default=[], help="Optional V5 neural opponent checkpoints (e.g. v5_psro_g4_s1, g4_s2) for mixed rush-pressure states")
    p.add_argument("--opp-frac", type=float, default=0.35, help="Share of target snapshots harvested against --opp-ckpts when provided (default: 0.35)")
    p.add_argument("--n-envs", type=int, default=128)
    p.add_argument("--max-steps", type=int, default=3500)
    p.add_argument("--frame-skip", type=int, default=6)
    p.add_argument("--max-ticks", type=int, default=12000)
    p.add_argument("--seed", type=int, default=202604)
    p.add_argument("--allow-hash-mismatch", action="store_true", default=True)
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    import btdb_env

    args = parse_args(argv)
    t0 = time.perf_counter()

    assert_zero_leakage_maps(ALL_TRAIN_MAPS)
    for mp in ALL_TRAIN_MAPS:
        if not (REPO_ROOT / mp).exists() and not Path(mp).exists():
            raise FileNotFoundError(f"Training map not found: {mp}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sim_hash_val = str(btdb_env.sim_hash(args.data_dir, list(ALL_TRAIN_MAPS)))
    obs_dim = int(btdb_env.V5_OBS_DIM)

    target_total = int(args.target_per_bucket)
    target_offside = target_total // 2
    target_ood = target_total - target_offside

    valid_opp_ckpts = [Path(p) for p in (args.opp_ckpts or []) if Path(p).exists()]
    opp_frac = float(args.opp_frac) if valid_opp_ckpts else 0.0

    print(
        f"[HARVEST-FARM-LADDER] out_dir={out_dir} | target/bucket={target_total} "
        f"(50% Offside={target_offside} + 50% OOD6={target_ood}) | "
        f"p1_mode={args.p1_mode} | opp_ckpts={len(valid_opp_ckpts)} (frac={opp_frac:.2f}) | "
        f"sim_hash={sim_hash_val[:16]}...",
        flush=True,
    )

    combined: Dict[str, List[Dict[str, Any]]] = {b: [] for b in BUCKET_NAMES}
    next_ep_id = 1

    def _merge(part: Dict[str, List[Dict[str, Any]]]) -> None:
        for b in BUCKET_NAMES:
            combined[b].extend(part.get(b, []))

    for pool_tag, pool_maps, pool_target, seed_off in (
        ("offside", [OFFSIDE_MAP], target_offside, 0),
        ("ood6", list(ZERO_LEAKAGE_OOD_TRAIN_MAPS), target_ood, 10000),
    ):
        opp_target_total = int(round(pool_target * opp_frac)) if valid_opp_ckpts else 0
        mirror_target = pool_target - opp_target_total

        # 1. Native Rust DfaReferenceBot mirror harvest
        if mirror_target > 0:
            t_dict = {b: mirror_target for b in BUCKET_NAMES}
            part, next_ep_id = _harvest_bot_mirror_pool(
                data_dir=args.data_dir,
                map_paths=pool_maps,
                p1_mode=int(args.p1_mode),
                source_label=f"dfa_ref_mirror_{pool_tag}",
                targets=t_dict,
                n_envs=int(args.n_envs),
                max_steps=int(args.max_steps),
                frame_skip=int(args.frame_skip),
                max_ticks=int(args.max_ticks),
                seed=int(args.seed) + seed_off + 11,
                episode_id_start=next_ep_id,
                prefer_dfa_ref=True,
            )
            _merge(part)

            # Top-up pass with ProFarm P0 if any bucket/map fell short of target
            pool_slugs = [Path(m).stem for m in pool_maps]
            n_pm = len(pool_slugs)
            base_pm = mirror_target // max(n_pm, 1)
            rem_pm = mirror_target % max(n_pm, 1)
            short_per_map: Dict[str, Dict[str, int]] = {}
            short: Dict[str, int] = {}
            for b in BUCKET_NAMES:
                have_m = Counter(r["map_slug"] for r in part[b])
                sm = {
                    pool_slugs[mi]: max(0, (base_pm + (1 if mi < rem_pm else 0)) - have_m.get(pool_slugs[mi], 0))
                    for mi in range(n_pm)
                }
                short_per_map[b] = sm
                short[b] = sum(sm.values())
            if any(v > 0 for v in short.values()):
                part2, next_ep_id = _harvest_bot_mirror_pool(
                    data_dir=args.data_dir,
                    map_paths=pool_maps,
                    p1_mode=int(args.p1_mode),
                    source_label=f"profarm_vs_m{args.p1_mode}_{pool_tag}",
                    targets=short,
                    n_envs=int(args.n_envs),
                    max_steps=int(args.max_steps),
                    frame_skip=int(args.frame_skip),
                    max_ticks=int(args.max_ticks),
                    seed=int(args.seed) + seed_off + 29,
                    episode_id_start=next_ep_id,
                    prefer_dfa_ref=False,
                    alt_profarm=True,
                    per_map_targets=short_per_map,
                )
                _merge(part2)

        # 2. Optional DfaReferenceBot vs V5 neural opponents
        if opp_target_total > 0 and valid_opp_ckpts:
            per_ckpt = opp_target_total // len(valid_opp_ckpts)
            rem_ckpt = opp_target_total % len(valid_opp_ckpts)
            for c_idx, ck_p in enumerate(valid_opp_ckpts):
                t_c = per_ckpt + (1 if c_idx < rem_ckpt else 0)
                if t_c <= 0:
                    continue
                ck_tag = ck_p.parent.name if ck_p.stem == "latest" else ck_p.stem
                part_v5, next_ep_id = _harvest_bot_vs_v5_opp_pool(
                    opp_ckpt=ck_p,
                    data_dir=args.data_dir,
                    map_paths=pool_maps,
                    source_label=f"dfa_ref_vs_{ck_tag}_{pool_tag}",
                    targets={b: t_c for b in BUCKET_NAMES},
                    n_envs=int(args.n_envs),
                    max_steps=int(args.max_steps),
                    frame_skip=int(args.frame_skip),
                    max_ticks=int(args.max_ticks),
                    seed=int(args.seed) + seed_off + 100 + c_idx * 37,
                    episode_id_start=next_ep_id,
                    allow_hash_mismatch=bool(args.allow_hash_mismatch),
                )
                _merge(part_v5)

    # Strict episode-level train/val split
    train_by_b, val_by_b = episode_split_records(combined, val_frac=float(args.val_frac), seed=int(args.seed) + 777)

    # Hard assertion: ZERO shared episode IDs between train & val across ALL buckets
    tr_eps = {int(r["episode_id"]) for recs in train_by_b.values() for r in recs}
    va_eps = {int(r["episode_id"]) for recs in val_by_b.values() for r in recs}
    assert tr_eps.isdisjoint(va_eps), "Episode leakage detected between train and val splits!"

    manifest: Dict[str, Any] = {
        "sim_hash": sim_hash_val,
        "obs_dim": obs_dim,
        "map_paths": list(ALL_TRAIN_MAPS),
        "forbidden_ood_eval_maps": sorted(FORBIDDEN_OOD_EVAL_MAPS),
        "val_frac": float(args.val_frac),
        "train_episodes": len(tr_eps),
        "val_episodes": len(va_eps),
        "buckets": {},
    }

    print("\n=== Farm Ladder Harvest Summary ===", flush=True)
    for b in BUCKET_NAMES:
        b_info: Dict[str, Any] = {}
        for split_name, recs in (("train", train_by_b[b]), ("val", val_by_b[b])):
            if split_name == "val" and not recs:
                continue
            out_path = out_dir / f"{b}_{split_name}.btdbarch"
            tuples = [(r["bytes"], int(r["round"]), str(r["source"])) for r in recs]
            hdr = save_fork_archive(out_path, tuples, sim_hash_val, obs_dim, ALL_TRAIN_MAPS)
            # Round-trip reload verification
            snaps_chk, _ = load_fork_archive(out_path, expected_sim_hash=sim_hash_val)
            assert len(snaps_chk) == len(recs), f"Reload mismatch for {out_path}"

            map_counts = Counter(r["map_slug"] for r in recs)
            offside_n = map_counts.get("offside", 0)
            ood_n = len(recs) - offside_n
            cashes = [float(r["cash"]) for r in recs]
            rounds = [int(r["round"]) for r in recs]
            sz_mb = out_path.stat().st_size / (1024.0 * 1024.0)
            b_info[split_name] = {
                "path": str(out_path),
                "count": len(recs),
                "size_mb": round(sz_mb, 3),
                "offside_count": int(offside_n),
                "ood_count": int(ood_n),
                "map_counts": dict(sorted(map_counts.items())),
                "round_range": [min(rounds), max(rounds)] if rounds else [0, 0],
                "cash_mean": round(float(np.mean(cashes)), 1) if cashes else 0.0,
                "cash_range": [round(min(cashes), 1), round(max(cashes), 1)] if cashes else [0.0, 0.0],
                "sources": hdr.get("sources", {}),
            }
            print(
                f"  {b:18s} [{split_name:5s}] n={len(recs):4d} ({sz_mb:5.2f} MB) | "
                f"offside={offside_n:4d} ({100.0*offside_n/max(len(recs),1):4.1f}%) ood6={ood_n:4d} | "
                f"R={b_info[split_name]['round_range']} cash=${b_info[split_name]['cash_mean']:.0f} "
                f"{b_info[split_name]['cash_range']} | maps={dict(sorted(map_counts.items()))}",
                flush=True,
            )
        manifest["buckets"][b] = b_info

    manifest_path = out_dir / "harvest_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    elapsed = time.perf_counter() - t0
    print(f"\n[HARVEST-FARM-LADDER DONE] Manifest -> {manifest_path} ({elapsed:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
