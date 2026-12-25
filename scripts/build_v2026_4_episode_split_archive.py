"""
Phase 2 Cycle 3 (Stage 1) — Strictly Episode-Split, Zero-Leakage, Symmetric P0<->P1
`btdb-sim-v2026.4-parity` R16-R28 DFA Fork Archive Builder.

Builds TWO completely disjoint archives under `data/fork_archives/`:
  1. `data/fork_archives/offside_v2026_4_r16_28_train.btdbarch` (~2,400-3,000 mirrored states)
  2. `data/fork_archives/offside_v2026_4_r16_28_eval.btdbarch`  (~600-800 mirrored states)

Strict Anti-Leakage & Authenticity Contract:
  - Frozen `v2026.4-parity` physics (`sim_hash = f27207811e27c047313f4a43ca43daf1e2b7b95996af71b18ce0527c1ccd1abc`).
  - Harvests authentic R16-R28 states stratified across `R16-18`, `R19-21`, `R22-24`, `R25-28`
    from diverse 100% DFA matches (neural v4, neural vs Grandmaster, patched DFAReferenceController
    mirrors, Grandmaster/ProFarm macro mirrors — NEVER `baked_W`).
  - Strictly deduplicates `(round, tick, sha256(snap_bytes))` AND canonical inner state SHA-256.
  - Splits by `source_episode_id` (80% train episodes / 20% eval episodes, stratified by source)
    STRICTLY BEFORE P0<->P1 mirroring so twin states can NEVER cross train/eval boundaries.
  - Mirrors every selected base state P0<->P1 (`0.000000` seat skew) strictly within its own split.
  - Hard-asserts zero overlap on `source_episode_id`, `(round, tick, sha256(snap_bytes))`, and
    canonical inner state SHA-256 across train and eval.
  - Verifies `load_fork_archive` loads both cleanly, retired archive is still rejected, and
    Rust neural-only slot guard blocks scripted bot slots from ever forking while allowing
    external neural slots to fork.
  - Writes `logs/phase2_c3/archive_manifest.json`.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import struct
import sys
import time
import zlib
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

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
from rl.train_v5 import V5_NUM_PTR_TYPES, V5_NUM_TYPES, V5_OBS_DIM, V5_ORACLE_K_DEFAULT
from scripts.build_fork_archive import (
    ARCHIVE_MAGIC,
    ROUND_BUCKETS,
    load_fork_archive,
    round_to_bucket,
)
from scripts.build_symmetric_brf_archive import (
    DFA_TOWER_KINDS,
    build_symmetric_pair,
    canonical_state_bytes,
    player_net_worth,
    unpack_env_snapshot_blob,
)
from scripts.test_dfa_feasibility import DFAReferenceController, build_oracle_role_priority

DATA_DIR = "data"
MAP_PATH = "data/maps/offside.toml"
EXPECTED_SIM_HASH_V2026_4 = "f27207811e27c047313f4a43ca43daf1e2b7b95996af71b18ce0527c1ccd1abc"
EXPECTED_PHYSICS_VERSION = "btdb-sim-v2026.4-parity"

TRAIN_OUT_DEFAULT = Path("data/fork_archives/offside_v2026_4_r16_28_train.btdbarch")
EVAL_OUT_DEFAULT = Path("data/fork_archives/offside_v2026_4_r16_28_eval.btdbarch")
MANIFEST_OUT_DEFAULT = Path("logs/phase2_c3/archive_manifest.json")

STRATA_R16_28: Tuple[Tuple[int, int, str], ...] = (
    (16, 18, "R16-18"),
    (19, 21, "R19-21"),
    (22, 24, "R22-24"),
    (25, 28, "R25-28"),
)


def round_to_stratum_c3(r: int) -> Optional[str]:
    for lo, hi, name in STRATA_R16_28:
        if lo <= r <= hi:
            return name
    return None


def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().lower()


@dataclass
class CandidateBaseRecord:
    source_episode_id: str
    source_label: str
    is_neural: bool
    round_num: int
    tick: int
    stratum: str
    base_blob: bytes
    swap_blob: bytes
    base_snap_sha256: str
    swap_snap_sha256: str
    h_base_inner: str
    h_swap_inner: str
    has_upg_farm: bool
    has_brf: bool
    has_smfc: bool
    has_gz: bool


def _state_features(st: Dict[str, Any]) -> Tuple[bool, bool, bool, bool]:
    all_t = st["players"][0]["towers"] + st["players"][1]["towers"]
    has_upg_farm = any(t["kind"] == "BananaFarm" and int(t["path1"]) >= 2 for t in all_t)
    has_brf = any(t["kind"] == "BananaFarm" and int(t["path1"]) >= 4 for t in all_t)
    has_smfc = any(t["kind"] == "DartMonkey" and int(t["path2"]) >= 4 for t in all_t)
    has_gz = any(t["kind"] == "MonkeyAce" and int(t["path2"]) >= 4 for t in all_t)
    return has_upg_farm, has_brf, has_smfc, has_gz


def _try_collect_candidate(
    env: Any,
    env_idx: int,
    ep_id: str,
    source_label: str,
    is_neural: bool,
    records: List[CandidateBaseRecord],
    seen_inner: Set[str],
    seen_rt_sha: Set[Tuple[int, int, str]],
    per_stratum_counts: Dict[str, int],
    per_stratum_caps: Dict[str, int],
    stats: Dict[str, int],
) -> Optional[int]:
    snap_r = int(env.snapshot_env_round(env_idx))
    sname = round_to_stratum_c3(snap_r)
    if sname is None:
        return None
    if per_stratum_counts[sname] >= per_stratum_caps.get(sname, 0):
        return None

    snap = env.snapshot_env(env_idx)
    blob = bytes(snap.to_bytes())
    pair = build_symmetric_pair(blob)
    if pair is None:
        stats["filter_skips"] += 1
        return None

    base_blob, swap_blob, h_base, h_swap, st = pair
    tick = int(st["tick"])
    r_exact = int(st["round"])
    sname_exact = round_to_stratum_c3(r_exact)
    if sname_exact is None or per_stratum_counts[sname_exact] >= per_stratum_caps.get(sname_exact, 0):
        return None

    base_sha = hashlib.sha256(base_blob).hexdigest()
    swap_sha = hashlib.sha256(swap_blob).hexdigest()
    key_b = (r_exact, tick, base_sha)
    key_s = (r_exact, tick, swap_sha)

    if (
        h_base in seen_inner
        or h_swap in seen_inner
        or key_b in seen_rt_sha
        or key_s in seen_rt_sha
    ):
        stats["dup_skips"] += 1
        return None

    # Validate swapped twin deserializes cleanly via Rust EnvSnapshot.from_bytes
    btdb_env.EnvSnapshot.from_bytes(swap_blob)

    seen_inner.add(h_base)
    seen_inner.add(h_swap)
    seen_rt_sha.add(key_b)
    seen_rt_sha.add(key_s)

    has_upg, has_brf, has_smfc, has_gz = _state_features(st)
    records.append(
        CandidateBaseRecord(
            source_episode_id=ep_id,
            source_label=source_label,
            is_neural=is_neural,
            round_num=r_exact,
            tick=tick,
            stratum=sname_exact,
            base_blob=base_blob,
            swap_blob=swap_blob,
            base_snap_sha256=base_sha,
            swap_snap_sha256=swap_sha,
            h_base_inner=h_base,
            h_swap_inner=h_swap,
            has_upg_farm=has_upg,
            has_brf=has_brf,
            has_smfc=has_smfc,
            has_gz=has_gz,
        )
    )
    per_stratum_counts[sname_exact] += 1
    stats[f"added_{sname_exact}"] += 1
    return r_exact


# =============================================================================
# Harvesters (All 100% DFA on v2026.4-parity, tracking strict source_episode_id)
# =============================================================================

@torch.no_grad()
def _harvest_v4_neural(
    p0_ckpt: Path,
    p0_is_legacy: bool,
    p1_ckpt: Optional[Path],
    p1_is_legacy: bool,
    p1_mode: int,
    source_label: str,
    records: List[CandidateBaseRecord],
    seen_inner: Set[str],
    seen_rt_sha: Set[Tuple[int, int, str]],
    source_caps: Dict[str, int],
    n_envs: int,
    n_steps: int,
    frame_skip: int,
    max_ticks: int,
    seed: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    rng: np.random.Generator,
) -> Dict[str, int]:
    is_neural_p1 = (p1_ckpt is not None and p1_mode == 0)
    m0, ck0 = load_spatial_model(
        str(p0_ckpt),
        device,
        expected_sim_hash=EXPECTED_SIM_HASH_V2026_4,
        allow_hash_mismatch=p0_is_legacy,
    )
    m0 = m0.to(device=device, dtype=amp_dtype).eval()
    if device.type == "cuda":
        m0.gru.flatten_parameters()
    s2r_mask0 = build_sim2real_obs_mask(V4_OBS_DIM, device, amp_dtype) if bool(ck0.get("sim2real", False)) else None

    m1 = None
    s2r_mask1 = None
    if is_neural_p1:
        m1, ck1 = load_spatial_model(
            str(p1_ckpt),
            device,
            expected_sim_hash=EXPECTED_SIM_HASH_V2026_4,
            allow_hash_mismatch=p1_is_legacy,
        )
        m1 = m1.to(device=device, dtype=amp_dtype).eval()
        if device.type == "cuda":
            m1.gru.flatten_parameters()
        s2r_mask1 = build_sim2real_obs_mask(V4_OBS_DIM, device, amp_dtype) if bool(ck1.get("sim2real", False)) else None

    env = btdb_env.VecOffsideEnv(
        DATA_DIR, n_envs, frame_skip, max_ticks, p1_mode, 0.0, False, [MAP_PATH], 0, True, False, seed
    )
    sp_table = torch.from_numpy(env.map_spatial_table()).to(device, dtype=amp_dtype)
    k_tab0 = m0.encode_coarse_table(sp_table)
    k_tab1 = m1.encode_coarse_table(sp_table) if m1 is not None else None
    bit_masks_64 = _make_bit_masks_64(device)
    swap_cols = _make_v4_swap_cols(device)

    obs0 = np.empty((n_envs, V4_OBS_DIM), dtype=np.uint16)
    tm0 = np.empty((n_envs, SPATIAL_NUM_TYPES), dtype=np.bool_)
    obs1_c = np.empty((n_envs, V4_P1_COMPACT_DIM), dtype=np.uint16) if is_neural_p1 else None
    tm1 = np.empty((n_envs, SPATIAL_NUM_TYPES), dtype=np.bool_) if is_neural_p1 else None
    mids = np.empty((n_envs,), dtype=np.int64)
    rew = np.empty((n_envs,), dtype=np.float32)
    done = np.empty((n_envs,), dtype=np.float32)
    rnd = np.empty((n_envs,), dtype=np.int32)
    win = np.empty((n_envs,), dtype=np.int32)

    if is_neural_p1:
        env.reset_spatial_into_bf16(obs0, tm0, None, obs_p1=obs1_c, type_mask_p1=tm1, map_ids=mids)
    else:
        env.reset_spatial_into_bf16(obs0, tm0, None, map_ids=mids)

    h0 = m0.init_hidden(n_envs, device, dtype=amp_dtype)
    h1 = m1.init_hidden(n_envs, device, dtype=amp_dtype) if m1 is not None else None
    o1_full = torch.empty((n_envs, V4_OBS_DIM), dtype=amp_dtype, device=device) if is_neural_p1 else None

    ep_seq = np.zeros((n_envs,), dtype=np.int32)
    last_cap_round = np.zeros((n_envs,), dtype=np.int32)
    env_phase = rng.integers(0, 10, size=n_envs)
    local_counts: Dict[str, int] = {nm: 0 for (_, _, nm) in STRATA_R16_28}
    stats: Dict[str, int] = defaultdict(int)
    max_r_seen = 1

    for step in range(n_steps):
        if all(local_counts[nm] >= source_caps.get(nm, 0) for (_, _, nm) in STRATA_R16_28):
            break

        o0_raw = torch.from_numpy(obs0).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
        o0_act = apply_sim2real_obs_mask(o0_raw, s2r_mask0) if s2r_mask0 is not None else o0_raw
        tm0_g = torch.from_numpy(tm0).to(device, non_blocking=True)
        mi_g = torch.from_numpy(mids).to(device, non_blocking=True)

        at0, ac0, af0, _, _, _, _, _, h0, _, _ = act_spatial_batch(
            m0, env, 0, None, o0_act, tm0_g, None, mi_g, k_tab0, h0, bit_masks_64,
            greedy=False, amp_dtype=amp_dtype,
        )

        at1 = ac1 = af1 = None
        if is_neural_p1 and m1 is not None and o1_full is not None and obs1_c is not None and tm1 is not None:
            o1_g28 = torch.from_numpy(obs1_c).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
            reconstruct_v4_p1_from_compact(o0_raw, o1_g28, swap_cols, out=o1_full)
            o1_act = apply_sim2real_obs_mask(o1_full, s2r_mask1) if s2r_mask1 is not None else o1_full
            tm1_g = torch.from_numpy(tm1).to(device, non_blocking=True)
            at1, ac1, af1, _, _, _, _, _, h1, _, _ = act_spatial_batch(
                m1, env, 1, None, o1_act, tm1_g, None, mi_g, k_tab1, h1, bit_masks_64,
                greedy=False, amp_dtype=amp_dtype,
            )

        env.step_spatial_into_bf16(
            at0, ac0, af0, at1, ac1, af1,
            obs0, tm0, None, rew, done, rnd, win,
            obs_p1=obs1_c, type_mask_p1=tm1, map_ids=mids,
        )

        d_mask = done > 0.5
        if d_mask.any():
            d_gpu = torch.from_numpy(d_mask).to(device)
            h0[:, d_gpu, :] = 0.0
            if h1 is not None:
                h1[:, d_gpu, :] = 0.0
            ep_seq[d_mask] += 1
            last_cap_round[d_mask] = 0

        cur_max = int(rnd.max())
        if cur_max > max_r_seen:
            max_r_seen = cur_max

        cand = np.flatnonzero((~d_mask) & (rnd >= 16) & (rnd <= 28))
        for i in cand:
            r = int(rnd[i])
            if r <= last_cap_round[i]:
                continue
            sname = round_to_stratum_c3(r)
            if sname is None or local_counts[sname] >= source_caps.get(sname, 0):
                continue
            if (step + int(env_phase[i])) % 5 != 0:
                continue
            ep_id = f"{source_label}:e{int(i)}:ep{int(ep_seq[i])}"
            cap_r = _try_collect_candidate(
                env, int(i), ep_id, source_label, True,
                records, seen_inner, seen_rt_sha, local_counts, source_caps, stats,
            )
            if cap_r is not None:
                last_cap_round[i] = cap_r

    print(
        f"  [NEURAL] {source_label:26s} | max_R={max_r_seen:2d} | filt={stats['filter_skips']:4d} | "
        f"dups={stats['dup_skips']:3d} | base: "
        + " ".join(f"{nm}:{local_counts[nm]}" for (_, _, nm) in STRATA_R16_28),
        flush=True,
    )
    return local_counts


def _harvest_dfa_ref_mirror(
    mode_p0: str,
    mode_p1: str,
    close_r0: int,
    close_r1: int,
    source_label: str,
    records: List[CandidateBaseRecord],
    seen_inner: Set[str],
    seen_rt_sha: Set[Tuple[int, int, str]],
    source_caps: Dict[str, int],
    n_envs: int,
    n_steps: int,
    frame_skip: int,
    max_ticks: int,
    seed: int,
    rng: np.random.Generator,
    noop_jitter_prob: float = 0.035,
) -> Dict[str, int]:
    """
    Runs Patched DFAReferenceController mirror games on v2026.4-parity (100% DFA: Plantations,
    Republics, BRFs, Juggs, Trip Darts, ODS/GZ, SMFC) with strict per-episode ID tracking.
    """
    env = btdb_env.VecOffsideEnv(
        DATA_DIR, n_envs, frame_skip, max_ticks, 0, 0.0, False, [MAP_PATH], 0, True, False, seed
    )
    cf, cxy = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
    rp = build_oracle_role_priority(MAP_PATH, DATA_DIR, cxy[0], cf[0].copy())
    ctrl0 = [DFAReferenceController(rp, cf[0].copy(), mode=mode_p0, close_round=close_r0) for _ in range(n_envs)]
    ctrl1 = [DFAReferenceController(rp, cf[0].copy(), mode=mode_p1, close_round=close_r1) for _ in range(n_envs)]

    obs0 = np.empty((n_envs, V5_OBS_DIM), dtype=np.uint16)
    tm0 = np.empty((n_envs, V5_NUM_TYPES), dtype=np.bool_)
    pm0 = np.empty((n_envs, V5_NUM_PTR_TYPES), dtype=np.uint32)
    c0 = np.empty((n_envs, 3, 2), dtype=np.uint64)
    obs1 = np.empty((n_envs, V5_OBS_DIM), dtype=np.uint16)
    tm1 = np.empty((n_envs, V5_NUM_TYPES), dtype=np.bool_)
    pm1 = np.empty((n_envs, V5_NUM_PTR_TYPES), dtype=np.uint32)
    c1 = np.empty((n_envs, 3, 2), dtype=np.uint64)
    rew = np.empty((n_envs,), dtype=np.float32)
    done = np.empty((n_envs,), dtype=np.float32)
    rnd = np.empty((n_envs,), dtype=np.int32)
    win = np.empty((n_envs,), dtype=np.int32)
    aw0 = np.ones((n_envs,), dtype=np.uint8)
    dt0 = np.ones((n_envs,), dtype=np.uint8)
    aw1 = np.ones((n_envs,), dtype=np.uint8)
    dt1 = np.ones((n_envs,), dtype=np.uint8)
    mids = np.empty((n_envs,), dtype=np.int64)

    env.reset_v5_into_bf16(
        obs0, tm0, pm0, place_mode="oracle_ptr", cand_bits_p0=c0,
        obs_p1=obs1, type_mask_p1=tm1, ptr_mask_p1=pm1, cand_bits_p1=c1, map_ids=mids,
    )

    ep_seq = np.zeros((n_envs,), dtype=np.int32)
    last_cap_round = np.zeros((n_envs,), dtype=np.int32)
    env_phase = rng.integers(0, 14, size=n_envs)
    local_counts: Dict[str, int] = {nm: 0 for (_, _, nm) in STRATA_R16_28}
    stats: Dict[str, int] = defaultdict(int)
    max_r_seen = 1

    at0 = np.zeros((n_envs,), dtype=np.int64)
    a10 = np.zeros((n_envs,), dtype=np.int64)
    a20 = np.zeros((n_envs,), dtype=np.int64)
    at1 = np.zeros((n_envs,), dtype=np.int64)
    a11 = np.zeros((n_envs,), dtype=np.int64)
    a21 = np.zeros((n_envs,), dtype=np.int64)

    for step in range(n_steps):
        if all(local_counts[nm] >= source_caps.get(nm, 0) for (_, _, nm) in STRATA_R16_28):
            break

        o0f = torch.from_numpy(obs0).view(torch.bfloat16).float().numpy()
        o1f = torch.from_numpy(obs1).view(torch.bfloat16).float().numpy()
        jit0 = rng.random(n_envs) < noop_jitter_prob
        jit1 = rng.random(n_envs) < noop_jitter_prob
        for i in range(n_envs):
            if jit0[i]:
                at0[i] = a10[i] = a20[i] = 0
            else:
                at0[i], a10[i], a20[i] = ctrl0[i].act_single(o0f[i], tm0[i], pm0[i], c0[i])
            if jit1[i]:
                at1[i] = a11[i] = a21[i] = 0
            else:
                at1[i], a11[i], a21[i] = ctrl1[i].act_single(o1f[i], tm1[i], pm1[i], c1[i])

        env.step_v5_into_bf16(
            at0, a10, a20, at1, a11, a21,
            obs0, tm0, pm0, rew, done, rnd, win, aw0, dt0,
            place_mode="oracle_ptr", cand_bits_p0=c0,
            obs_p1=obs1, type_mask_p1=tm1, ptr_mask_p1=pm1, cand_bits_p1=c1,
            awake_p1=aw1, dt_p1=dt1, map_ids=mids,
        )

        d_mask = done > 0.5
        if d_mask.any():
            ep_seq[d_mask] += 1
            last_cap_round[d_mask] = 0

        cur_max = int(rnd.max())
        if cur_max > max_r_seen:
            max_r_seen = cur_max

        cand = np.flatnonzero((~d_mask) & (rnd >= 16) & (rnd <= 28))
        for i in cand:
            r = int(rnd[i])
            if r <= last_cap_round[i]:
                continue
            sname = round_to_stratum_c3(r)
            if sname is None or local_counts[sname] >= source_caps.get(sname, 0):
                continue
            if (step + int(env_phase[i])) % 7 != 0:
                continue
            ep_id = f"{source_label}:e{int(i)}:ep{int(ep_seq[i])}"
            cap_r = _try_collect_candidate(
                env, int(i), ep_id, source_label, False,
                records, seen_inner, seen_rt_sha, local_counts, source_caps, stats,
            )
            if cap_r is not None:
                last_cap_round[i] = cap_r

    print(
        f"  [DFAREF] {source_label:26s} | max_R={max_r_seen:2d} | filt={stats['filter_skips']:4d} | "
        f"dups={stats['dup_skips']:3d} | base: "
        + " ".join(f"{nm}:{local_counts[nm]}" for (_, _, nm) in STRATA_R16_28),
        flush=True,
    )
    return local_counts


def _harvest_dfa_bot_mirror(
    p0_bot: str,
    p1_mode: int,
    source_label: str,
    records: List[CandidateBaseRecord],
    seen_inner: Set[str],
    seen_rt_sha: Set[Tuple[int, int, str]],
    source_caps: Dict[str, int],
    n_envs: int,
    n_steps: int,
    frame_skip: int,
    max_ticks: int,
    seed: int,
    rng: np.random.Generator,
    noop_jitter_prob: float = 0.025,
    farm_style: str = "standard",
) -> Dict[str, int]:
    use_gm = p0_bot == "grandmaster"
    use_pf = p0_bot == "profarm"
    assert use_gm or use_pf
    assert p1_mode in (5, 17, 21)

    env = btdb_env.VecOffsideEnv(
        DATA_DIR, n_envs, frame_skip, max_ticks, p1_mode, 0.0, False, [MAP_PATH], 0, True, False, seed
    )
    obs0 = np.empty((n_envs, V4_OBS_DIM), dtype=np.uint16)
    tm0 = np.empty((n_envs, SPATIAL_NUM_TYPES), dtype=np.bool_)
    rew = np.empty((n_envs,), dtype=np.float32)
    done = np.empty((n_envs,), dtype=np.float32)
    rnd = np.empty((n_envs,), dtype=np.int32)
    win = np.empty((n_envs,), dtype=np.int32)

    env.reset_spatial_into_bf16(obs0, tm0)
    ep_seq = np.zeros((n_envs,), dtype=np.int32)
    last_cap_round = np.zeros((n_envs,), dtype=np.int32)
    env_phase = rng.integers(0, 12, size=n_envs)
    local_counts: Dict[str, int] = {nm: 0 for (_, _, nm) in STRATA_R16_28}
    stats: Dict[str, int] = defaultdict(int)
    max_r_seen = 1

    for step in range(n_steps):
        if all(local_counts[nm] >= source_caps.get(nm, 0) for (_, _, nm) in STRATA_R16_28):
            break

        at, ac, af, _ = env.expert_greedy_spatial_actions(use_profarm=use_pf, use_grandmaster=use_gm)
        if farm_style == "brf":
            is_send = ((at >= 18) & (at <= 40)) | (at == 45)
            suppress = is_send & (rnd >= 15) & (rnd <= 25)
            at = np.where(suppress, 0, at)
            want_brf = (rnd >= 16) & ((at == 0) | (at == 2)) & tm0[:, 6]
            at = np.where(want_brf, 6, at)
        if noop_jitter_prob > 0.0:
            jit = rng.random(n_envs) < noop_jitter_prob
            if jit.any():
                at = np.where(jit, 0, at)

        env.step_spatial_into_bf16(at, ac, af, None, None, None, obs0, tm0, None, rew, done, rnd, win)

        d_mask = done > 0.5
        if d_mask.any():
            ep_seq[d_mask] += 1
            last_cap_round[d_mask] = 0

        cur_max = int(rnd.max())
        if cur_max > max_r_seen:
            max_r_seen = cur_max

        cand = np.flatnonzero((~d_mask) & (rnd >= 16) & (rnd <= 28))
        for i in cand:
            r = int(rnd[i])
            if r <= last_cap_round[i]:
                continue
            sname = round_to_stratum_c3(r)
            if sname is None or local_counts[sname] >= source_caps.get(sname, 0):
                continue
            if (step + int(env_phase[i])) % 6 != 0:
                continue
            ep_id = f"{source_label}:e{int(i)}:ep{int(ep_seq[i])}"
            cap_r = _try_collect_candidate(
                env, int(i), ep_id, source_label, False,
                records, seen_inner, seen_rt_sha, local_counts, source_caps, stats,
            )
            if cap_r is not None:
                last_cap_round[i] = cap_r

    print(
        f"  [BOT   ] {source_label:26s} | max_R={max_r_seen:2d} | filt={stats['filter_skips']:4d} | "
        f"dups={stats['dup_skips']:3d} | base: "
        + " ".join(f"{nm}:{local_counts[nm]}" for (_, _, nm) in STRATA_R16_28),
        flush=True,
    )
    return local_counts


# =============================================================================
# Episode-Split -> Within-Split Mirror -> Save -> Strict Audit & Guard Tests
# =============================================================================

def _split_episodes_80_20(
    candidates: List[CandidateBaseRecord],
    eval_frac: float,
    rng: np.random.Generator,
) -> Tuple[List[CandidateBaseRecord], List[CandidateBaseRecord], Set[str], Set[str]]:
    """
    Splits candidates STRICTLY by `source_episode_id` (stratified by `source_label`)
    BEFORE any mirroring occurs.
    """
    eps_by_source: Dict[str, Set[str]] = defaultdict(set)
    for rec in candidates:
        eps_by_source[rec.source_label].add(rec.source_episode_id)

    train_eps: Set[str] = set()
    eval_eps: Set[str] = set()
    for src in sorted(eps_by_source.keys()):
        ep_list = sorted(eps_by_source[src])
        perm = rng.permutation(len(ep_list))
        ep_shuf = [ep_list[i] for i in perm]
        n_eval = max(1, int(round(len(ep_shuf) * eval_frac)))
        if len(ep_shuf) >= 2 and n_eval >= len(ep_shuf):
            n_eval = len(ep_shuf) - 1
        eval_eps.update(ep_shuf[:n_eval])
        train_eps.update(ep_shuf[n_eval:])

    assert len(train_eps & eval_eps) == 0, "LEAKAGE: train_eps and eval_eps overlap!"
    train_cands = [r for r in candidates if r.source_episode_id in train_eps]
    eval_cands = [r for r in candidates if r.source_episode_id in eval_eps]
    return train_cands, eval_cands, train_eps, eval_eps


def _stratify_select_base(
    cands: List[CandidateBaseRecord],
    target_per_stratum: int,
    rng: np.random.Generator,
) -> List[CandidateBaseRecord]:
    by_s: Dict[str, List[CandidateBaseRecord]] = {nm: [] for (_, _, nm) in STRATA_R16_28}
    for r in cands:
        by_s[r.stratum].append(r)

    selected: List[CandidateBaseRecord] = []
    for (_, _, nm) in STRATA_R16_28:
        pool = by_s[nm]
        if len(pool) > target_per_stratum:
            # Prefer neural + diverse episodes proportionally by shuffling cleanly
            idx = rng.choice(len(pool), size=target_per_stratum, replace=False)
            pool = [pool[int(i)] for i in idx]
        selected.extend(pool)
    return selected


def _mirror_and_save_split(
    out_path: Path,
    split_name: str,
    base_records: List[CandidateBaseRecord],
    sim_hash: str,
    rng: np.random.Generator,
) -> Dict[str, Any]:
    """
    Mirrors each selected base record P0<->P1 STRICTLY WITHIN its own split, shuffles,
    and writes a `BTDBARCHv1` archive.
    """
    expanded: List[Tuple[bytes, int, str, str, int, bool, bool, str, str]] = []
    for r in base_records:
        expanded.append((
            r.base_blob, r.round_num, r.source_label, r.source_episode_id,
            r.tick, r.is_neural, False, r.base_snap_sha256, r.h_base_inner,
        ))
        expanded.append((
            r.swap_blob, r.round_num, r.source_label, r.source_episode_id,
            r.tick, r.is_neural, True, r.swap_snap_sha256, r.h_swap_inner,
        ))

    perm = rng.permutation(len(expanded))
    expanded = [expanded[int(i)] for i in perm]

    bucket_counts: Dict[str, int] = {nm: 0 for (_, _, nm) in ROUND_BUCKETS}
    strata_counts: Dict[str, int] = {nm: 0 for (_, _, nm) in STRATA_R16_28}
    source_counts: Dict[str, int] = defaultdict(int)
    records_meta: List[Dict[str, Any]] = []
    chunks: List[bytes] = []
    neural_count = 0
    swapped_count = 0
    ep_ids: Set[str] = set()

    for blob, rnd, src, ep_id, tick, is_n, is_sw, snap_sha, inner_sha in expanded:
        bname = round_to_bucket(rnd)
        if bname is not None:
            bucket_counts[bname] += 1
        sname = round_to_stratum_c3(rnd)
        if sname is not None:
            strata_counts[sname] += 1
        source_counts[src] += 1
        ep_ids.add(ep_id)
        if is_n:
            neural_count += 1
        if is_sw:
            swapped_count += 1
        records_meta.append({
            "round": int(rnd),
            "tick": int(tick),
            "source": str(src),
            "source_episode_id": str(ep_id),
            "neural": bool(is_n),
            "swapped_twin": bool(is_sw),
            "snap_sha256": str(snap_sha),
            "inner_sha256": str(inner_sha),
            "len": len(blob),
        })
        chunks.append(blob)

    header: Dict[str, Any] = {
        "magic": ARCHIVE_MAGIC.decode("ascii"),
        "split": split_name,
        "episode_split_before_mirror": True,
        "sim_hash": str(sim_hash),
        "sim_physics_version": EXPECTED_PHYSICS_VERSION,
        "obs_dim": int(V4_OBS_DIM),
        "map_paths": [MAP_PATH],
        "dfa_only": True,
        "symmetric_p0_p1_pairs": True,
        "dedup_key": "(round, tick, sha256(snap_bytes)) + sha256(canonical_inner_MatchStateSnapshot)",
        "unique_source_episodes": len(ep_ids),
        "base_pairs": len(records_meta) // 2,
        "swapped_twins": int(swapped_count),
        "neural_records": int(neural_count),
        "neural_frac": round(neural_count / max(len(records_meta), 1), 4),
        "strata": strata_counts,
        "buckets": bucket_counts,
        "sources": dict(sorted(source_counts.items())),
        "num_records": len(records_meta),
        "records_meta": records_meta,
    }
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    compressed = zlib.compress(b"".join(chunks), level=6)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(out_path) + ".tmp")
    with open(tmp, "wb") as f:
        f.write(ARCHIVE_MAGIC)
        f.write(struct.pack("<I", len(hdr_bytes)))
        f.write(hdr_bytes)
        f.write(compressed)
    os.replace(tmp, out_path)
    return header


def _audit_single_archive(path: Path, expected_sim_hash: str) -> Dict[str, Any]:
    snaps, hdr = load_fork_archive(path, expected_sim_hash=expected_sim_hash)
    n = len(snaps)
    assert n > 0 and n % 2 == 0, f"Invalid snapshot count {n} in {path}"
    assert hdr["sim_hash"] == expected_sim_hash

    inner_hashes: Set[str] = set()
    rt_sha_keys: Set[Tuple[int, int, str]] = set()
    ep_ids: Set[str] = set()
    strata_counts: Dict[str, int] = {nm: 0 for (_, _, nm) in STRATA_R16_28}
    sums_p0: Dict[str, float] = defaultdict(float)
    sums_p1: Dict[str, float] = defaultdict(float)
    cov_counts: Dict[str, int] = defaultdict(int)
    max_life_diff = 0
    max_nw_ratio = 1.0

    for idx, s in enumerate(snaps):
        meta = hdr["records_meta"][idx]
        ep_ids.add(str(meta["source_episode_id"]))
        blob = bytes(s.to_bytes())
        _, _, _, _, _, state_bytes = unpack_env_snapshot_blob(blob)
        st = json.loads(state_bytes)
        assert st.get("winner") is None, "Finished game found in archive!"

        r = int(st["round"])
        tick = int(st["tick"])
        assert 16 <= r <= 28, f"Round {r} out of R16-R28!"
        sname = round_to_stratum_c3(r)
        assert sname is not None
        strata_counts[sname] += 1

        h_inner = hashlib.sha256(canonical_state_bytes(st)).hexdigest()
        rt_key = (r, tick, hashlib.sha256(blob).hexdigest())
        inner_hashes.add(h_inner)
        rt_sha_keys.add(rt_key)

        p0, p1 = st["players"]
        for p in (p0, p1):
            for t in p["towers"]:
                assert t["kind"] in DFA_TOWER_KINDS, f"Non-DFA tower {t['kind']}!"

        l0, l1 = int(p0["lives"]), int(p1["lives"])
        max_life_diff = max(max_life_diff, abs(l0 - l1))
        assert l0 > 0 and l1 > 0 and abs(l0 - l1) <= 100
        nw0, nw1 = player_net_worth(p0), player_net_worth(p1)
        nw_ratio = max(nw0, nw1) / max(min(nw0, nw1), 1e-6)
        max_nw_ratio = max(max_nw_ratio, nw_ratio)
        assert nw_ratio <= 2.5 + 1e-6

        for acc, p, nw in ((sums_p0, p0, nw0), (sums_p1, p1, nw1)):
            acc["net_worth"] += nw
            acc["lives"] += float(p["lives"])
            acc["farms"] += sum(1 for t in p["towers"] if t["kind"] == "BananaFarm")
            acc["plantations"] += sum(1 for t in p["towers"] if t["kind"] == "BananaFarm" and int(t["path1"]) >= 2)
            acc["republics"] += sum(1 for t in p["towers"] if t["kind"] == "BananaFarm" and int(t["path1"]) >= 3)
            acc["brfs"] += sum(1 for t in p["towers"] if t["kind"] == "BananaFarm" and int(t["path1"]) >= 4)
            acc["juggs"] += sum(1 for t in p["towers"] if t["kind"] == "DartMonkey" and int(t["path1"]) >= 4)
            acc["smfcs"] += sum(1 for t in p["towers"] if t["kind"] == "DartMonkey" and int(t["path2"]) >= 4)
            acc["ods"] += sum(1 for t in p["towers"] if t["kind"] == "MonkeyAce" and int(t["path2"]) >= 3)
            acc["gzs"] += sum(1 for t in p["towers"] if t["kind"] == "MonkeyAce" and int(t["path2"]) >= 4)

        all_t = p0["towers"] + p1["towers"]
        if any(t["kind"] == "BananaFarm" and int(t["path1"]) >= 2 for t in all_t):
            cov_counts["plantation_2_0_plus"] += 1
        if any(t["kind"] == "BananaFarm" and int(t["path1"]) >= 3 for t in all_t):
            cov_counts["republic_3_0_plus"] += 1
        if any(t["kind"] == "BananaFarm" and int(t["path1"]) >= 4 for t in all_t):
            cov_counts["brf_4_x"] += 1
        if any(t["kind"] == "DartMonkey" and int(t["path1"]) >= 4 for t in all_t):
            cov_counts["jugg_4_x"] += 1
        if any(t["kind"] == "DartMonkey" and int(t["path2"]) >= 4 for t in all_t):
            cov_counts["smfc_x_4"] += 1
        if any(t["kind"] == "MonkeyAce" and int(t["path2"]) >= 3 for t in all_t):
            cov_counts["ods_x_3_plus"] += 1
        if any(t["kind"] == "MonkeyAce" and int(t["path2"]) >= 4 for t in all_t):
            cov_counts["gz_x_4"] += 1

    assert len(inner_hashes) == n, f"Inner hash dedup failed: {len(inner_hashes)} != {n}"
    assert len(rt_sha_keys) == n, f"(round,tick,sha) dedup failed: {len(rt_sha_keys)} != {n}"

    symmetry: Dict[str, Dict[str, float]] = {}
    for k in ("net_worth", "lives", "farms", "plantations", "republics", "brfs", "juggs", "smfcs", "ods", "gzs"):
        a0 = sums_p0[k] / n
        a1 = sums_p1[k] / n
        assert abs(a0 - a1) < 1e-9, f"P0/P1 skew on {k}: {a0} vs {a1}"
        symmetry[k] = {"p0_mean": round(a0, 4), "p1_mean": round(a1, 4), "abs_skew": round(abs(a0 - a1), 8)}

    cov_pct = {k: round(100.0 * cov_counts[k] / n, 2) for k in sorted(cov_counts.keys())}

    return {
        "path": str(path).replace("\\", "/"),
        "sha256": _sha256_file(path),
        "size_mb": round(path.stat().st_size / (1024.0 * 1024.0), 3),
        "sim_hash": hdr["sim_hash"],
        "num_records": n,
        "base_pairs": n // 2,
        "unique_source_episodes": len(ep_ids),
        "unique_inner_states": len(inner_hashes),
        "unique_round_tick_sha": len(rt_sha_keys),
        "neural_records": int(hdr["neural_records"]),
        "neural_frac": float(hdr["neural_frac"]),
        "strata": strata_counts,
        "sources": hdr["sources"],
        "max_life_diff": int(max_life_diff),
        "max_nw_ratio": round(float(max_nw_ratio), 4),
        "symmetry_p0_p1": symmetry,
        "coverage_pct": cov_pct,
        "_ep_ids": ep_ids,
        "_inner_hashes": inner_hashes,
        "_rt_sha_keys": rt_sha_keys,
        "_snaps": snaps,
    }


def _verify_neural_only_fork_guard(train_snaps: List[Any]) -> Dict[str, Any]:
    """
    Live integration check on `btdb_env.VecOffsideEnv(mode=23)` with `fork_prob=1.0`:
    - External neural slots MUST fork cleanly into R16-R28 on episode reset (`is_forked == 1`).
    - Scripted bot slots MUST NEVER fork (`is_forked == 0`, round == 1 on reset).
    Also verifies retired leaked archive is still hard-rejected by `load_fork_archive`.
    """
    retired_path = Path("data/fork_archives/offside_dfa_brf_r14_35_v4.btdbarch")
    retired_blocked = False
    if retired_path.exists():
        try:
            load_fork_archive(retired_path)
        except ValueError:
            retired_blocked = True
        assert retired_blocked, "Retired archive guard FAILED to block leaked archive!"

    # Mode 23 with N=32 has exact 20 external neural slots and 12 scripted bot slots!
    n_test = 32
    env = btdb_env.VecOffsideEnv(
        DATA_DIR, n_test, 6, 36000, 23, 0.0, False, [MAP_PATH], 0, True, False, 77777
    )
    env.set_fork_archive(train_snaps, 1.0)
    ext_set = set(int(x) for x in env.external_p1_indices())
    bot_set = set(range(n_test)) - ext_set
    assert len(ext_set) == 20 and len(bot_set) == 12, f"Unexpected mode=23 split: ext={len(ext_set)} bot={len(bot_set)}"

    obs0 = np.empty((n_test, V4_OBS_DIM), dtype=np.uint16)
    tm0 = np.empty((n_test, SPATIAL_NUM_TYPES), dtype=np.bool_)
    obs1_c = np.empty((n_test, V4_P1_COMPACT_DIM), dtype=np.uint16)
    tm1 = np.empty((n_test, SPATIAL_NUM_TYPES), dtype=np.bool_)
    rew = np.empty((n_test,), dtype=np.float32)
    done = np.empty((n_test,), dtype=np.float32)
    rnd = np.empty((n_test,), dtype=np.int32)
    win = np.empty((n_test,), dtype=np.int32)
    is_fk = np.empty((n_test,), dtype=np.uint8)
    env.reset_spatial_into_bf16(obs0, tm0, None, obs_p1=obs1_c, type_mask_p1=tm1)

    # Step with Noop until natural bloons kill players (by R1-R8) and trigger episode resets!
    zeros_n = np.zeros((n_test,), dtype=np.int64)
    ext_resets = 0
    ext_forked = 0
    bot_resets = 0
    bot_forked = 0
    for _ in range(1500):
        env.step_spatial_into_bf16(
            zeros_n, zeros_n, zeros_n, zeros_n, zeros_n, zeros_n,
            obs0, tm0, None, rew, done, rnd, win,
            obs_p1=obs1_c, type_mask_p1=tm1, is_forked_out=is_fk,
        )
        for i in np.flatnonzero(done > 0.5):
            idx = int(i)
            post_r = int(env.snapshot_env_round(idx))
            if idx in ext_set:
                ext_resets += 1
                if int(is_fk[idx]) == 1 and 16 <= post_r <= 28:
                    ext_forked += 1
            else:
                bot_resets += 1
                assert int(is_fk[idx]) == 0, f"NEURAL-ONLY GUARD BREACH: bot slot {idx} reported is_forked=1!"
                assert post_r == 1, f"NEURAL-ONLY GUARD BREACH: bot slot {idx} reset to R{post_r} != R1!"
        if ext_resets >= 20 and bot_resets >= 12:
            break

    assert ext_resets > 0 and ext_forked == ext_resets, (
        f"Expected all {ext_resets} external neural resets to fork at fork_prob=1.0, got {ext_forked}"
    )
    assert bot_resets > 0 and bot_forked == 0, (
        f"Expected 0 bot forks across {bot_resets} bot resets, got {bot_forked}"
    )
    return {
        "retired_archive_blocked": retired_blocked,
        "mode23_external_slots": len(ext_set),
        "mode23_bot_slots": len(bot_set),
        "external_resets_observed": ext_resets,
        "external_resets_forked_r16_28": ext_forked,
        "bot_resets_observed": bot_resets,
        "bot_resets_forked": bot_forked,
        "neural_only_slot_guard_pass": True,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Build strictly episode-split v2026.4 R16-R28 symmetric fork archives")
    ap.add_argument("--train-out", default=str(TRAIN_OUT_DEFAULT))
    ap.add_argument("--eval-out", default=str(EVAL_OUT_DEFAULT))
    ap.add_argument("--manifest-out", default=str(MANIFEST_OUT_DEFAULT))
    ap.add_argument("--train-base-per-stratum", type=int, default=350)  # 350*4*2 = 2,800 mirrored train states
    ap.add_argument("--eval-base-per-stratum", type=int, default=85)    # 85*4*2  =   680 mirrored eval states
    ap.add_argument("--seed", type=int, default=20260403)
    ap.add_argument("--verify-only", action="store_true", help="Audit existing train/eval archives and write manifest")
    args = ap.parse_args()

    t0 = time.perf_counter()
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    sim_hash_val = str(btdb_env.sim_hash(DATA_DIR, [MAP_PATH]))
    phys_ver = str(getattr(btdb_env, "SIM_PHYSICS_VERSION", "unknown"))
    assert sim_hash_val == EXPECTED_SIM_HASH_V2026_4, f"sim_hash mismatch: {sim_hash_val}"
    assert phys_ver == EXPECTED_PHYSICS_VERSION, f"physics mismatch: {phys_ver}"

    train_out = Path(args.train_out)
    eval_out = Path(args.eval_out)
    candidates: List[CandidateBaseRecord] = []
    raw_eps: Set[str] = set()
    train_eps_all: Set[str] = set()
    eval_eps_all: Set[str] = set()
    raw_by_s: Dict[str, int] = {}

    if not args.verify_only:
        print(
            f"[C3-ARCHIVE] Building strictly episode-split v2026.4 R16-R28 symmetric fork archives\n"
            f"  sim_hash = {sim_hash_val} ({phys_ver})\n"
            f"  targets  = train {args.train_base_per_stratum*4*2} mirrored ({args.train_base_per_stratum}/stratum base) | "
            f"eval {args.eval_base_per_stratum*4*2} mirrored ({args.eval_base_per_stratum}/stratum base)",
            flush=True,
        )

        seen_inner: Set[str] = set()
        seen_rt_sha: Set[Tuple[int, int, str]] = set()

        # -------------------------------------------------------------------------
        # 1. Diverse Neural v4 Matchups on v2026.4-parity (ZERO baked_W!)
        # -------------------------------------------------------------------------
        ck_macro = Path("checkpoints_macro_v1/v4_macro_v1/spatial_latest.pt")
        ck_psro = Path("checkpoints_psro/v4_psro_g3/spatial_latest.pt")
        ck_c2a = Path("checkpoints_phase2_c2/c2_a_lam095/spatial_latest.pt")
        ck_c2b = Path("checkpoints_phase2_c2/c2_b_lam099/spatial_latest.pt")

        neural_jobs = [
            # (p0_ckpt, p0_leg, p1_ckpt, p1_leg, p1_mode, label, caps, n_envs, n_steps, seed)
            (ck_macro, True, ck_psro, True, 0, "v4_macro_vs_psro_g3",
             {"R16-18": 140, "R19-21": 100, "R22-24": 60, "R25-28": 40}, 128, 2200, 31001),
            (ck_macro, True, ck_macro, True, 0, "v4_macro_mirror",
             {"R16-18": 120, "R19-21": 100, "R22-24": 60, "R25-28": 40}, 128, 2200, 31002),
            (ck_macro, True, None, False, 21, "v4_macro_vs_GM",
             {"R16-18": 140, "R19-21": 120, "R22-24": 100, "R25-28": 60}, 128, 2600, 31003),
            (ck_c2a, False, None, False, 21, "c2_a_lam095_vs_GM",
             {"R16-18": 120, "R19-21": 100, "R22-24": 80, "R25-28": 40}, 128, 2400, 31004),
            (ck_c2b, False, None, False, 21, "c2_b_lam099_vs_GM",
             {"R16-18": 120, "R19-21": 100, "R22-24": 80, "R25-28": 40}, 128, 2400, 31005),
        ]
        for p0, p0l, p1, p1l, pm, lbl, caps, ne, ns, sd in neural_jobs:
            _harvest_v4_neural(
                p0, p0l, p1, p1l, pm, lbl,
                candidates, seen_inner, seen_rt_sha, caps,
                ne, ns, 6, 48000, sd, device, amp_dtype, rng,
            )

        # -------------------------------------------------------------------------
        # 2. Patched DFAReferenceController Mirrors (authentic Plantations/Republics/BRFs/Juggs/ODS/GZ/SMFC!)
        # -------------------------------------------------------------------------
        dfaref_jobs = [
            ("endurance_mirror", "endurance_mirror", 28, 28, "DFARef_endurance_mirror",
             {"R16-18": 160, "R19-21": 180, "R22-24": 220, "R25-28": 260}, 64, 3400, 32001, 0.035),
            ("outscale", "outscale", 25, 25, "DFARef_outscale_r25",
             {"R16-18": 120, "R19-21": 140, "R22-24": 160, "R25-28": 140}, 64, 3200, 32002, 0.045),
            ("endurance_mirror", "outscale", 28, 23, "DFARef_endur_vs_outscale",
             {"R16-18": 100, "R19-21": 120, "R22-24": 140, "R25-28": 120}, 64, 3200, 32003, 0.040),
        ]
        for m0, m1, c0, c1, lbl, caps, ne, ns, sd, jit in dfaref_jobs:
            _harvest_dfa_ref_mirror(
                m0, m1, c0, c1, lbl,
                candidates, seen_inner, seen_rt_sha, caps,
                ne, ns, 6, 48000, sd, rng, noop_jitter_prob=jit,
            )

        # -------------------------------------------------------------------------
        # 3. Grandmaster & ProFarm DFA Macro Mirrors (100% DFA)
        # -------------------------------------------------------------------------
        bot_jobs = [
            ("grandmaster", 21, "GM_vs_GM_std", {"R16-18": 140, "R19-21": 140, "R22-24": 140, "R25-28": 140},
             128, 3400, 33001, 0.025, "standard"),
            ("grandmaster", 21, "GM_vs_GM_brf", {"R16-18": 140, "R19-21": 160, "R22-24": 180, "R25-28": 200},
             128, 3600, 33002, 0.025, "brf"),
            ("profarm", 21, "ProFarm_vs_GM_brf", {"R16-18": 120, "R19-21": 140, "R22-24": 140, "R25-28": 140},
             128, 3400, 33003, 0.025, "brf"),
        ]
        for p0b, p1m, lbl, caps, ne, ns, sd, jit, fstyle in bot_jobs:
            _harvest_dfa_bot_mirror(
                p0b, p1m, lbl,
                candidates, seen_inner, seen_rt_sha, caps,
                ne, ns, 6, 48000, sd, rng, noop_jitter_prob=jit, farm_style=fstyle,
            )

        # Report total harvested pool before episode splitting
        raw_by_s = {nm: sum(1 for r in candidates if r.stratum == nm) for (_, _, nm) in STRATA_R16_28}
        raw_eps = {r.source_episode_id for r in candidates}
        print(
            f"\n[C3-ARCHIVE] Harvested {len(candidates)} unique base states across {len(raw_eps)} distinct "
            f"source episodes | raw strata={raw_by_s}",
            flush=True,
        )

        # CRITICAL: Split by source_episode_id (80% train / 20% eval) STRICTLY BEFORE P0<->P1 mirroring!
        train_pool, eval_pool, train_eps_all, eval_eps_all = _split_episodes_80_20(candidates, 0.20, rng)
        assert len(train_eps_all & eval_eps_all) == 0, "LEAKAGE DETECTED in episode split!"

        train_base = _stratify_select_base(train_pool, args.train_base_per_stratum, rng)
        eval_base = _stratify_select_base(eval_pool, args.eval_base_per_stratum, rng)

        _mirror_and_save_split(train_out, "train", train_base, sim_hash_val, rng)
        _mirror_and_save_split(eval_out, "eval", eval_base, sim_hash_val, rng)

    # Reload BOTH via load_fork_archive & run full zero-leakage + symmetry + guard audits!
    train_audit = _audit_single_archive(train_out, sim_hash_val)
    eval_audit = _audit_single_archive(eval_out, sim_hash_val)

    ep_overlap = train_audit["_ep_ids"] & eval_audit["_ep_ids"]
    inner_overlap = train_audit["_inner_hashes"] & eval_audit["_inner_hashes"]
    rt_overlap = train_audit["_rt_sha_keys"] & eval_audit["_rt_sha_keys"]

    assert len(ep_overlap) == 0, f"FATAL LEAKAGE: {len(ep_overlap)} shared source_episode_ids!"
    assert len(inner_overlap) == 0, f"FATAL LEAKAGE: {len(inner_overlap)} shared inner state hashes!"
    assert len(rt_overlap) == 0, f"FATAL LEAKAGE: {len(rt_overlap)} shared (round,tick,sha) keys!"
    assert 2400 <= train_audit["num_records"] <= 3000, f"Train size {train_audit['num_records']} outside [2400, 3000]"
    assert 600 <= eval_audit["num_records"] <= 800, f"Eval size {eval_audit['num_records']} outside [600, 800]"

    guard_audit = _verify_neural_only_fork_guard(train_audit["_snaps"])

    # Strip internal sets/snaps before writing JSON manifest
    def _clean(a: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in a.items() if not k.startswith("_")}

    manifest_out = Path(args.manifest_out)
    existing_raw_harvest: Optional[Dict[str, Any]] = None
    if args.verify_only and manifest_out.exists():
        try:
            prev_manifest = json.loads(manifest_out.read_text(encoding="utf-8"))
            if isinstance(prev_manifest, dict) and isinstance(prev_manifest.get("raw_harvest"), dict):
                existing_raw_harvest = prev_manifest["raw_harvest"]
        except Exception:
            existing_raw_harvest = None

    raw_harvest_section = (
        existing_raw_harvest
        if (args.verify_only and existing_raw_harvest is not None)
        else {
            "total_unique_base_states": len(candidates),
            "total_unique_source_episodes": len(raw_eps),
            "train_split_episodes": len(train_eps_all),
            "eval_split_episodes": len(eval_eps_all),
            "raw_strata_base": raw_by_s,
        }
    )

    manifest = {
        "timestamp_utc": _utc_now(),
        "seed": int(args.seed),
        "sim_hash": sim_hash_val,
        "sim_physics_version": phys_ver,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "raw_harvest": raw_harvest_section,
        "anti_leakage_assertions": {
            "split_by_source_episode_before_mirror": True,
            "shared_episode_ids": len(ep_overlap),
            "shared_inner_state_hashes": len(inner_overlap),
            "shared_round_tick_sha_keys": len(rt_overlap),
            "zero_leakage_pass": True,
        },
        "fork_guard_verification": guard_audit,
        "train_archive": _clean(train_audit),
        "eval_archive": _clean(eval_audit),
    }

    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    tmp_m = manifest_out.with_suffix(".json.tmp")
    tmp_m.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    os.replace(tmp_m, manifest_out)

    print("\n================ CYCLE 3 EPISODE-SPLIT ARCHIVE AUDIT ================", flush=True)
    for tag, a in (("TRAIN", train_audit), ("EVAL ", eval_audit)):
        print(
            f"  [{tag}] {a['path']} ({a['size_mb']:.2f} MB) | records={a['num_records']} "
            f"({a['base_pairs']} base x 2 mirrors) | eps={a['unique_source_episodes']} | "
            f"neural={a['neural_records']} ({100.0*a['neural_frac']:.1f}%)",
            flush=True,
        )
        print(f"          strata={a['strata']}", flush=True)
        print(f"          coverage(%)={a['coverage_pct']}", flush=True)
        print(
            f"          max_abs_seat_skew={max(v['abs_skew'] for v in a['symmetry_p0_p1'].values()):.6f} | "
            f"sources={a['sources']}",
            flush=True,
        )
    print(
        f"  [ANTI-LEAKAGE] shared_ep_ids={len(ep_overlap)} | shared_inner_hashes={len(inner_overlap)} | "
        f"shared_(round,tick,sha)={len(rt_overlap)} -> PASS",
        flush=True,
    )
    print(
        f"  [FORK-GUARD  ] retired_blocked={guard_audit['retired_archive_blocked']} | "
        f"ext_forked={guard_audit['external_resets_forked_r16_28']}/{guard_audit['external_resets_observed']} | "
        f"bot_forked={guard_audit['bot_resets_forked']}/{guard_audit['bot_resets_observed']} -> PASS",
        flush=True,
    )
    print(f"  [MANIFEST    ] Saved {manifest_out} in {time.perf_counter() - t0:.1f}s", flush=True)
    print("=====================================================================\n", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
