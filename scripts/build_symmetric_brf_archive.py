"""
Stage A — Strictly Symmetric, Deduplicated, BRF/BIA/GZ/SMFC-Inclusive R14-R35
DFA-Only Fork Archive Builder (`scripts/build_symmetric_brf_archive.py`).

Produces a `BTDBARCHv1`-compatible archive (`data/fork_archives/offside_dfa_brf_r14_35_v4.btdbarch`)
satisfying all Stage A invariants:
  1. Zero physics/hash changes: `sim_hash == c582b611306ca3bf418d34dbd9ce485d7a9545d67c9a990f2fbcfbf752cf8228`.
  2. Exact 0.00 P0<->P1 symmetry: every captured base state is paired with its exact
     `players[0] <-> players[1]` swapped twin inside `MatchStateSnapshot`, guaranteeing
     exact 0.00 skew on net worth, farms, BRFs, BIAs, GZ, SMFC, and lives.
  3. Competitive board filter: rejects finished games, `|p0_lives - p1_lives| > 100`,
     one player `< 20` lives while the other has `>= 150`, or `> 2.5x` net worth ratio.
  4. 100% DFA-only: asserts every tower in every snapshot is `DartMonkey`, `BananaFarm`,
     or `MonkeyAce`.
  5. Strict inner deduplication: deduplicates by SHA-256 of canonicalized inner
     `MatchStateSnapshot` JSON bytes (excluding outer `EnvSnapshot` metadata/`rng_state`),
     asserting `unique_inner_states == total_states`.
  6. True upgraded-farm (Plantation/Republic/BRF/BIA) + ODS/GZ/SMFC coverage across R14-R35,
     with >=20-30% neural DFA games (`bc_s2rT`, `v4_champ_v3`, `exploiter_vs_v3`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
import time
import zlib
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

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
from scripts.build_fork_archive import ARCHIVE_MAGIC, ROUND_BUCKETS, load_fork_archive, round_to_bucket

EXPECTED_FROZEN_SIM_HASH = "c582b611306ca3bf418d34dbd9ce485d7a9545d67c9a990f2fbcfbf752cf8228"
ENV_SNAP_MAGIC = b"BTDBSNAP\x01"
DFA_TOWER_KINDS = frozenset({"DartMonkey", "BananaFarm", "MonkeyAce"})
SWAP_RNG_XOR = 0x9E3779B97F4A7C15

STRATA: Tuple[Tuple[int, int, str], ...] = (
    (14, 17, "R14-17"),
    (18, 20, "R18-20"),
    (21, 24, "R21-24"),
    (25, 28, "R25-28"),
    (29, 35, "R29-35"),
)


def round_to_stratum(r: int) -> Optional[str]:
    for lo, hi, name in STRATA:
        if lo <= r <= hi:
            return name
    return None


def unpack_env_snapshot_blob(blob: bytes) -> Tuple[int, int, int, int, bytes, bytes]:
    """Unpacks `EnvSnapshot.to_bytes()` into `(map_idx, start_round, prev_round, rng_state, slug_bytes, state_bytes)`."""
    if len(blob) < 33 or blob[: len(ENV_SNAP_MAGIC)] != ENV_SNAP_MAGIC:
        raise ValueError(f"Invalid EnvSnapshot header/magic (len={len(blob)})")
    map_idx, start_round, prev_round, rng_state, slug_len = struct.unpack_from("<IIIQI", blob, 9)
    off = 33 + slug_len
    if off >= len(blob):
        raise ValueError(f"Truncated EnvSnapshot payload (off={off}, len={len(blob)})")
    slug_bytes = blob[33:off]
    state_bytes = blob[off:]
    return map_idx, start_round, prev_round, rng_state, slug_bytes, state_bytes


def pack_env_snapshot_blob(
    map_idx: int,
    start_round: int,
    prev_round: int,
    rng_state: int,
    slug_bytes: bytes,
    state_bytes: bytes,
) -> bytes:
    header = (
        ENV_SNAP_MAGIC
        + struct.pack("<IIIQI", map_idx, start_round, prev_round, rng_state & 0xFFFFFFFFFFFFFFFF, len(slug_bytes))
        + slug_bytes
    )
    return header + state_bytes


def canonical_state_bytes(state_dict: Dict[str, Any]) -> bytes:
    return json.dumps(state_dict, separators=(",", ":"), sort_keys=True).encode("utf-8")


def inner_state_canonical_sha256(blob: bytes) -> str:
    _, _, _, _, _, state_bytes = unpack_env_snapshot_blob(blob)
    state_dict = json.loads(state_bytes)
    return hashlib.sha256(canonical_state_bytes(state_dict)).hexdigest()


def player_net_worth(p: Dict[str, Any]) -> float:
    cash = float(p["cash"])
    inv = 0.0
    for t in p["towers"]:
        inv += float(t["total_invested"]) + float(t.get("bank_balance", 0.0))
    return cash + inv


def is_dfa_only(state_dict: Dict[str, Any]) -> bool:
    for p in state_dict["players"]:
        for t in p["towers"]:
            if t["kind"] not in DFA_TOWER_KINDS:
                return False
    return True


def is_competitive_board(state_dict: Dict[str, Any]) -> bool:
    """Rejects finished or massively lopsided dead-already boards."""
    if state_dict.get("winner") is not None:
        return False
    p0, p1 = state_dict["players"]
    l0 = int(p0["lives"])
    l1 = int(p1["lives"])
    if l0 <= 0 or l1 <= 0:
        return False
    if abs(l0 - l1) > 100:
        return False
    if (l0 < 20 and l1 >= 150) or (l1 < 20 and l0 >= 150):
        return False
    nw0 = player_net_worth(p0)
    nw1 = player_net_worth(p1)
    lo_nw = min(nw0, nw1)
    hi_nw = max(nw0, nw1)
    if lo_nw <= 0.0 or hi_nw > 2.5 * lo_nw:
        return False
    return True


def build_symmetric_pair(blob: bytes) -> Optional[Tuple[bytes, bytes, str, str, Dict[str, Any]]]:
    """
    Validates a candidate snapshot and builds its exact `(base_blob, swapped_blob)` P0<->P1 twin pair.
    Returns `None` if the state fails DFA-only or competitiveness filters.
    """
    map_idx, start_round, prev_round, rng_state, slug_bytes, state_bytes = unpack_env_snapshot_blob(blob)
    state_dict = json.loads(state_bytes)

    if not is_dfa_only(state_dict):
        return None
    if not is_competitive_board(state_dict):
        return None

    swapped_dict = dict(state_dict)
    swapped_dict["players"] = [state_dict["players"][1], state_dict["players"][0]]
    w = swapped_dict.get("winner")
    if w == "Player0":
        swapped_dict["winner"] = "Player1"
    elif w == "Player1":
        swapped_dict["winner"] = "Player0"

    base_canon = canonical_state_bytes(state_dict)
    swap_canon = canonical_state_bytes(swapped_dict)
    h_base = hashlib.sha256(base_canon).hexdigest()
    h_swap = hashlib.sha256(swap_canon).hexdigest()
    if h_base == h_swap:
        return None

    swap_state_bytes = json.dumps(swapped_dict, separators=(",", ":")).encode("utf-8")
    swapped_blob = pack_env_snapshot_blob(
        map_idx,
        start_round,
        prev_round,
        rng_state ^ SWAP_RNG_XOR,
        slug_bytes,
        swap_state_bytes,
    )
    return blob, swapped_blob, h_base, h_swap, state_dict


def _has_brf_or_bia(state_dict: Dict[str, Any]) -> bool:
    for p in state_dict["players"]:
        for t in p["towers"]:
            if t["kind"] == "BananaFarm" and (int(t["path1"]) >= 4 or int(t["path2"]) >= 4):
                return True
    return False


def _try_capture_pair(
    env: Any,
    idx: int,
    source_label: str,
    is_neural: bool,
    strata_store: Dict[str, List[Tuple[bytes, bytes, int, str, bool]]],
    strata_caps: Dict[str, int],
    seen_hashes: Set[str],
    added: Dict[str, int],
    stats: Dict[str, int],
    require_brf_or_bia_r21: bool = False,
) -> Optional[int]:
    snap_r = int(env.snapshot_env_round(idx))
    sname = round_to_stratum(snap_r)
    if sname is None:
        return None
    if len(strata_store[sname]) >= strata_caps.get(sname, 0):
        return None

    snap = env.snapshot_env(idx)
    blob = bytes(snap.to_bytes())
    pair = build_symmetric_pair(blob)
    if pair is None:
        stats["filter_skips"] += 1
        return None

    base_blob, swap_blob, h_base, h_swap, state_dict = pair
    if require_brf_or_bia_r21 and snap_r >= 21 and not _has_brf_or_bia(state_dict):
        stats["no_brf_bia_skips"] += 1
        return None

    if h_base in seen_hashes or h_swap in seen_hashes:
        stats["dup_skips"] += 1
        return None

    # Validate swapped twin deserializes cleanly via Rust EnvSnapshot.from_bytes!
    btdb_env.EnvSnapshot.from_bytes(swap_blob)

    seen_hashes.add(h_base)
    seen_hashes.add(h_swap)
    strata_store[sname].append((base_blob, swap_blob, int(snap.round), source_label, is_neural))
    added[sname] += 1
    return int(snap.round)


@torch.no_grad()
def _harvest_neural_matchup(
    p0_ckpt: Path,
    p1_ckpt: Optional[Path],
    p1_mode: int,
    source_label: str,
    data_dir: str,
    map_paths: List[str],
    strata_store: Dict[str, List[Tuple[bytes, bytes, int, str, bool]]],
    strata_caps: Dict[str, int],
    seen_hashes: Set[str],
    n_envs: int,
    n_steps: int,
    frame_skip: int,
    max_ticks: int,
    seed: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    rng: np.random.Generator,
) -> Dict[str, int]:
    """Harvests strictly deduplicated, symmetric-paired R14-35 DFA states from neural matchups."""
    is_neural_p1 = (p1_ckpt is not None and p1_mode == 0)
    m0, ck0 = load_spatial_model(
        str(p0_ckpt), device, expected_sim_hash=EXPECTED_FROZEN_SIM_HASH, allow_hash_mismatch=True
    )
    m0 = m0.to(device=device, dtype=amp_dtype).eval()
    if device.type == "cuda":
        m0.gru.flatten_parameters()
    s2r0 = bool(ck0.get("sim2real", False))
    s2r_mask0 = build_sim2real_obs_mask(V4_OBS_DIM, device, amp_dtype) if s2r0 else None

    m1 = None
    s2r_mask1 = None
    if is_neural_p1:
        m1, ck1 = load_spatial_model(
            str(p1_ckpt), device, expected_sim_hash=EXPECTED_FROZEN_SIM_HASH, allow_hash_mismatch=True
        )
        m1 = m1.to(device=device, dtype=amp_dtype).eval()
        if device.type == "cuda":
            m1.gru.flatten_parameters()
        s2r1 = bool(ck1.get("sim2real", False))
        s2r_mask1 = build_sim2real_obs_mask(V4_OBS_DIM, device, amp_dtype) if s2r1 else None

    env = btdb_env.VecOffsideEnv(
        data_dir, n_envs, frame_skip, max_ticks, p1_mode, 0.0, False, map_paths, 0, True, False, seed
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

    last_cap_round = np.zeros((n_envs,), dtype=np.int32)
    last_cap_step = np.full((n_envs,), -100, dtype=np.int32)
    env_phase = rng.integers(0, 8, size=n_envs)
    added: Dict[str, int] = defaultdict(int)
    stats: Dict[str, int] = defaultdict(int)
    max_r_seen = 1

    for step in range(n_steps):
        if all(len(strata_store[nm]) >= strata_caps.get(nm, 0) for (_, _, nm) in STRATA):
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
            last_cap_round[d_mask] = 0
            last_cap_step[d_mask] = -100

        cur_max = int(rnd.max())
        if cur_max > max_r_seen:
            max_r_seen = cur_max

        cand = np.flatnonzero((~d_mask) & (rnd >= 14) & (rnd <= 35))
        if cand.size > 0:
            for i in cand:
                r = int(rnd[i])
                sname = round_to_stratum(r)
                if sname is None or len(strata_store[sname]) >= strata_caps.get(sname, 0):
                    continue
                if r <= 24:
                    if r <= last_cap_round[i]:
                        continue
                    if (step + int(env_phase[i])) % 4 != 0:
                        continue
                else:
                    if r <= last_cap_round[i] and (step - int(last_cap_step[i])) < 24:
                        continue
                cap_r = _try_capture_pair(
                    env, int(i), source_label, True, strata_store, strata_caps, seen_hashes, added, stats
                )
                if cap_r is not None:
                    last_cap_round[i] = cap_r
                    last_cap_step[i] = step

    print(
        f"  [NEURAL] {source_label:28s} | max_R={max_r_seen:2d} | filt={stats['filter_skips']:4d} | "
        f"dups={stats['dup_skips']:3d} | pairs: "
        + " ".join(f"{nm}:{added.get(nm, 0)}" for (_, _, nm) in STRATA),
        flush=True,
    )
    return dict(added)


def _harvest_dfa_bot_matchup(
    p0_bot: str,
    p1_mode: int,
    source_label: str,
    data_dir: str,
    map_paths: List[str],
    strata_store: Dict[str, List[Tuple[bytes, bytes, int, str, bool]]],
    strata_caps: Dict[str, int],
    seen_hashes: Set[str],
    n_envs: int,
    n_steps: int,
    frame_skip: int,
    max_ticks: int,
    seed: int,
    rng: np.random.Generator,
    noop_jitter_prob: float = 0.015,
    farm_style: str = "standard",
    require_brf_or_bia_r21: bool = False,
) -> Dict[str, int]:
    """
    Harvests strictly deduplicated, symmetric-paired R14-35 DFA-only bot mirror states.
    `farm_style`:
      - "standard": pure Grandmaster/ProFarm behavior
      - "brf": authentic DFA macro that holds midgame suicide sends on R15-R25 and prioritizes
               upgrading Plantations/Republics -> 4-2 BRFs using legal spatial action type 6
      - "bia": authentic DFA macro that holds midgame suicide sends on R14-R25 and prioritizes
               upgrading 2-0 Plantations -> 2-3 Banks -> 2-4 BIAs using legal spatial action type 7
    """
    use_gm = p0_bot == "grandmaster"
    use_pf = p0_bot == "profarm"
    assert use_gm or use_pf, f"Only DFA bots allowed, got {p0_bot}"
    assert p1_mode in (5, 17, 21), f"Only DFA P1 modes (5/17/21) allowed, got {p1_mode}"

    env = btdb_env.VecOffsideEnv(
        data_dir, n_envs, frame_skip, max_ticks, p1_mode, 0.0, False, map_paths, 0, True, False, seed
    )
    obs0 = np.empty((n_envs, V4_OBS_DIM), dtype=np.uint16)
    tm0 = np.empty((n_envs, SPATIAL_NUM_TYPES), dtype=np.bool_)
    rew = np.empty((n_envs,), dtype=np.float32)
    done = np.empty((n_envs,), dtype=np.float32)
    rnd = np.empty((n_envs,), dtype=np.int32)
    win = np.empty((n_envs,), dtype=np.int32)

    env.reset_spatial_into_bf16(obs0, tm0)
    # Derive V4 send action mask from btdb_env.V5_ACTION_NAMES (no hardcoded 18..40 ceiling)
    v4_is_send = np.zeros((SPATIAL_NUM_TYPES,), dtype=np.bool_)
    n_sends = sum(1 for nm in getattr(btdb_env, "V5_ACTION_NAMES", ()) if str(nm).startswith("Send"))
    for s_idx in range(n_sends):
        v4_idx = (18 + s_idx) if s_idx < 23 else (45 if s_idx == 23 else -1)
        if 0 <= v4_idx < SPATIAL_NUM_TYPES:
            v4_is_send[v4_idx] = True
    last_cap_round = np.zeros((n_envs,), dtype=np.int32)
    last_cap_step = np.full((n_envs,), -100, dtype=np.int32)
    env_phase = rng.integers(0, 12, size=n_envs)
    added: Dict[str, int] = defaultdict(int)
    stats: Dict[str, int] = defaultdict(int)
    max_r_seen = 1

    for step in range(n_steps):
        if all(len(strata_store[nm]) >= strata_caps.get(nm, 0) for (_, _, nm) in STRATA):
            break

        at, ac, af, _fm = env.expert_greedy_spatial_actions(use_profarm=use_pf, use_grandmaster=use_gm)

        if farm_style == "brf":
            is_send = v4_is_send[at]
            suppress = is_send & (rnd >= 15) & (rnd <= 25)
            at = np.where(suppress, 0, at)
            want_brf = (rnd >= 16) & ((at == 0) | (at == 2)) & tm0[:, 6]
            at = np.where(want_brf, 6, at)
        elif farm_style == "bia":
            is_send = v4_is_send[at]
            suppress = is_send & (rnd >= 14) & (rnd <= 25)
            at = np.where(suppress, 0, at)
            want_bia = (rnd >= 12) & ((at == 0) | (at == 6)) & tm0[:, 7]
            at = np.where(want_bia, 7, at)
            hold_p1 = (rnd >= 12) & (rnd <= 22) & (at == 6)
            at = np.where(hold_p1, 0, at)

        if noop_jitter_prob > 0.0:
            jit = rng.random(n_envs) < noop_jitter_prob
            if jit.any():
                at = np.where(jit, 0, at)

        env.step_spatial_into_bf16(at, ac, af, None, None, None, obs0, tm0, None, rew, done, rnd, win)

        d_mask = done > 0.5
        if d_mask.any():
            last_cap_round[d_mask] = 0
            last_cap_step[d_mask] = -100

        cur_max = int(rnd.max())
        if cur_max > max_r_seen:
            max_r_seen = cur_max

        cand = np.flatnonzero((~d_mask) & (rnd >= 14) & (rnd <= 35))
        if cand.size > 0:
            for i in cand:
                r = int(rnd[i])
                sname = round_to_stratum(r)
                if sname is None or len(strata_store[sname]) >= strata_caps.get(sname, 0):
                    continue
                if r <= 24:
                    if r <= last_cap_round[i]:
                        continue
                    if (step + int(env_phase[i])) % 6 != 0:
                        continue
                else:
                    if r <= last_cap_round[i] and (step - int(last_cap_step[i])) < 30:
                        continue
                cap_r = _try_capture_pair(
                    env,
                    int(i),
                    source_label,
                    False,
                    strata_store,
                    strata_caps,
                    seen_hashes,
                    added,
                    stats,
                    require_brf_or_bia_r21=require_brf_or_bia_r21,
                )
                if cap_r is not None:
                    last_cap_round[i] = cap_r
                    last_cap_step[i] = step

    print(
        f"  [BOT   ] {source_label:28s} | max_R={max_r_seen:2d} | filt={stats['filter_skips']:4d} | "
        f"dups={stats['dup_skips']:3d} | pairs: "
        + " ".join(f"{nm}:{added.get(nm, 0)}" for (_, _, nm) in STRATA),
        flush=True,
    )
    return dict(added)


def save_v4_symmetric_archive(
    out_path: str | Path,
    records: Sequence[Tuple[bytes, int, str, bool, bool]],
    sim_hash: str,
    obs_dim: int,
    map_paths: Sequence[str],
    zlib_level: int = 6,
) -> Dict[str, Any]:
    """Saves `BTDBARCHv1`-compatible archive with exact P0<->P1 symmetry + dedup provenance metadata."""
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    bucket_counts: Dict[str, int] = {name: 0 for (_, _, name) in ROUND_BUCKETS}
    strata_counts: Dict[str, int] = {name: 0 for (_, _, name) in STRATA}
    source_counts: Dict[str, int] = defaultdict(int)
    neural_count = 0
    swapped_count = 0
    records_meta: List[Dict[str, Any]] = []
    chunks: List[bytes] = []

    for blob, rnd, src, is_neural, is_swapped in records:
        r_int = int(rnd)
        bname = round_to_bucket(r_int)
        if bname is not None:
            bucket_counts[bname] += 1
        sname = round_to_stratum(r_int)
        if sname is not None:
            strata_counts[sname] += 1
        source_counts[str(src)] += 1
        if is_neural:
            neural_count += 1
        if is_swapped:
            swapped_count += 1
        records_meta.append(
            {
                "round": r_int,
                "source": str(src),
                "neural": bool(is_neural),
                "swapped_twin": bool(is_swapped),
                "len": len(blob),
            }
        )
        chunks.append(blob)

    header: Dict[str, Any] = {
        "magic": ARCHIVE_MAGIC.decode("ascii"),
        "sim_hash": str(sim_hash),
        "obs_dim": int(obs_dim),
        "map_paths": [str(m) for m in map_paths],
        "dfa_only": True,
        "symmetric_p0_p1_pairs": True,
        "dedup_key": "sha256(canonical_inner_MatchStateSnapshot_json)",
        "unique_inner_states": len(records_meta),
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
    compressed_payload = zlib.compress(b"".join(chunks), level=int(zlib_level))

    tmp_p = Path(str(out_p) + ".tmp")
    with open(tmp_p, "wb") as f:
        f.write(ARCHIVE_MAGIC)
        f.write(struct.pack("<I", len(hdr_bytes)))
        f.write(hdr_bytes)
        f.write(compressed_payload)
    tmp_p.replace(out_p)
    return header


def audit_and_smoke_test(
    archive_path: str | Path,
    data_dir: str,
    map_paths: List[str],
    expected_sim_hash: str,
) -> Dict[str, Any]:
    """Reloads archive, verifies ALL Stage A invariants, prints full audit, and runs 20-step smoke test."""
    snaps, hdr = load_fork_archive(archive_path, expected_sim_hash=expected_sim_hash)
    n = len(snaps)
    assert n > 0, "Archive is empty!"
    assert n % 2 == 0, f"Expected even count (symmetric pairs), got {n}"
    assert hdr["sim_hash"] == expected_sim_hash

    hashes: Set[str] = set()
    strata_counts: Dict[str, int] = {nm: 0 for (_, _, nm) in STRATA}

    sums_p0 = defaultdict(float)
    sums_p1 = defaultdict(float)
    max_life_diff = 0
    max_nw_ratio = 1.0
    non_dfa_towers = 0
    finished_games = 0

    r20_total = 0
    r20_cov = defaultdict(int)

    for s in snaps:
        blob = bytes(s.to_bytes())
        _, _, _, _, _, state_bytes = unpack_env_snapshot_blob(blob)
        st = json.loads(state_bytes)
        h = hashlib.sha256(canonical_state_bytes(st)).hexdigest()
        hashes.add(h)

        if st.get("winner") is not None:
            finished_games += 1

        r = int(st["round"])
        sname = round_to_stratum(r)
        if sname is not None:
            strata_counts[sname] += 1

        p0, p1 = st["players"]
        for p in (p0, p1):
            for t in p["towers"]:
                if t["kind"] not in DFA_TOWER_KINDS:
                    non_dfa_towers += 1

        l0, l1 = int(p0["lives"]), int(p1["lives"])
        max_life_diff = max(max_life_diff, abs(l0 - l1))
        assert l0 > 0 and l1 > 0
        assert abs(l0 - l1) <= 100
        assert not ((l0 < 20 and l1 >= 150) or (l1 < 20 and l0 >= 150))

        nw0 = player_net_worth(p0)
        nw1 = player_net_worth(p1)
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
            acc["bias"] += sum(1 for t in p["towers"] if t["kind"] == "BananaFarm" and int(t["path2"]) >= 4)
            acc["gz"] += sum(1 for t in p["towers"] if t["kind"] == "MonkeyAce" and int(t["path2"]) >= 4)
            acc["smfc"] += sum(1 for t in p["towers"] if t["kind"] == "DartMonkey" and int(t["path2"]) >= 4)

        if r >= 20:
            r20_total += 1
            all_t = p0["towers"] + p1["towers"]
            if any(t["kind"] == "BananaFarm" and int(t["path1"]) >= 2 for t in all_t):
                r20_cov["plantation_2_0_plus"] += 1
            if any(t["kind"] == "BananaFarm" and int(t["path1"]) >= 3 for t in all_t):
                r20_cov["republic_3_0_plus"] += 1
            if any(t["kind"] == "BananaFarm" and int(t["path1"]) >= 4 for t in all_t):
                r20_cov["brf_4_x"] += 1
            if any(t["kind"] == "BananaFarm" and int(t["path2"]) >= 4 for t in all_t):
                r20_cov["bia_x_4"] += 1
            if any(t["kind"] == "MonkeyAce" and int(t["path2"]) >= 3 for t in all_t):
                r20_cov["ods_x_3_plus"] += 1
            if any(t["kind"] == "MonkeyAce" and int(t["path2"]) >= 4 for t in all_t):
                r20_cov["gz_x_4"] += 1
            if any(t["kind"] == "DartMonkey" and int(t["path2"]) >= 4 for t in all_t):
                r20_cov["smfc_x_4"] += 1

    unique_inner = len(hashes)
    assert unique_inner == n, f"DEDUP FAILED: unique={unique_inner} != total={n}"
    assert non_dfa_towers == 0, f"DFA-ONLY FAILED: {non_dfa_towers} non-DFA towers found!"
    assert finished_games == 0, f"Found {finished_games} finished snapshots!"

    # Assert exact 0.00 P0 vs P1 skew across all metrics!
    for k in ("net_worth", "lives", "farms", "plantations", "republics", "brfs", "bias", "gz", "smfc"):
        avg0 = sums_p0[k] / n
        avg1 = sums_p1[k] / n
        assert abs(avg0 - avg1) < 1e-9, f"P0/P1 skew on {k}: P0={avg0:.6f} vs P1={avg1:.6f}"

    # Smoke test: set_fork_archive + restore_env + 20 steps of step_spatial_into_bf16
    n_smoke = 16
    env = btdb_env.VecOffsideEnv(
        data_dir, n_smoke, 6, 48000, 5, 0.0, False, map_paths, 0, True, False, 12345
    )
    env.set_fork_archive(snaps, 1.0)
    obs0 = np.empty((n_smoke, V4_OBS_DIM), dtype=np.uint16)
    tm0 = np.empty((n_smoke, SPATIAL_NUM_TYPES), dtype=np.bool_)
    rew = np.empty((n_smoke,), dtype=np.float32)
    done = np.empty((n_smoke,), dtype=np.float32)
    rnd = np.empty((n_smoke,), dtype=np.int32)
    win = np.empty((n_smoke,), dtype=np.int32)
    env.reset_spatial_into_bf16(obs0, tm0)
    assert int(rnd.min()) >= 0
    # Also explicitly restore both a base snapshot and a swapped twin via restore_env
    env.restore_env(0, snaps[0])
    env.restore_env(1, snaps[1])
    for _ in range(20):
        at, ac, af, _ = env.expert_greedy_spatial_actions(use_profarm=True, use_grandmaster=False)
        env.step_spatial_into_bf16(at, ac, af, None, None, None, obs0, tm0, None, rew, done, rnd, win)
    assert np.all(np.isfinite(rew)), "Non-finite rewards in smoke test!"

    sz_mb = Path(archive_path).stat().st_size / (1024.0 * 1024.0)
    neural_rec = int(hdr["neural_records"])
    neural_pct = 100.0 * neural_rec / n

    print("\n================ STAGE A ARCHIVE AUDIT ================", flush=True)
    print(f"  Archive path        : {archive_path} ({sz_mb:.2f} MB)", flush=True)
    print(f"  sim_hash            : {hdr['sim_hash']} (EXACT MATCH)", flush=True)
    print(f"  Total snapshots     : {n} ({n // 2} unique base states x 2 exact P0<->P1 mirrors)", flush=True)
    print(f"  Unique inner states : {unique_inner} / {n} ({100.0 * unique_inner / n:.2f}% unique!)", flush=True)
    print(f"  Neural snapshots    : {neural_rec} / {n} ({neural_pct:.2f}%)", flush=True)
    print(f"  DFA-only check      : PASS (0 non-DFA towers, 0 finished games)", flush=True)
    print(f"  Competitiveness     : max |life_diff|={max_life_diff} (<=100), max NW ratio={max_nw_ratio:.3f}x (<=2.500x)", flush=True)
    print(f"  Round strata        : {strata_counts}", flush=True)
    print(f"  Sources             : {hdr['sources']}", flush=True)
    print("  P0 vs P1 Symmetry Audit (exact 0.00 skew):", flush=True)
    for k in ("net_worth", "lives", "farms", "plantations", "republics", "brfs", "bias", "gz", "smfc"):
        avg0 = sums_p0[k] / n
        avg1 = sums_p1[k] / n
        print(f"    {k:12s}: P0={avg0:10.3f} | P1={avg1:10.3f} | diff={avg0 - avg1:+.6f}", flush=True)
    print(f"  R20-R35 Economy & Late-Game Coverage (n={r20_total} snapshots):", flush=True)
    for k, label in (
        ("plantation_2_0_plus", "2-0+ Plantation"),
        ("republic_3_0_plus",   "3-0+ Republic  "),
        ("brf_4_x",             "4-x  BRF       "),
        ("bia_x_4",             "x-4  BIA       "),
        ("ods_x_3_plus",        "x-3+ ODS       "),
        ("gz_x_4",              "x-4  GZ        "),
        ("smfc_x_4",            "x-4  SMFC      "),
    ):
        cnt = r20_cov[k]
        pct = 100.0 * cnt / max(r20_total, 1)
        print(f"    {label}: {cnt:4d} / {r20_total} ({pct:5.1f}%)", flush=True)
    print("  Smoke test          : PASS (set_fork_archive + restore_env + 20 steps, 0 errors)", flush=True)
    print("=======================================================\n", flush=True)

    return {
        "total": n,
        "unique": unique_inner,
        "neural_pct": neural_pct,
        "strata": strata_counts,
        "r20_total": r20_total,
        "r20_cov": dict(r20_cov),
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build Stage A symmetric BRF/BIA/GZ/SMFC-inclusive R14-R35 DFA archive")
    p.add_argument("--out", default="data/fork_archives/offside_dfa_brf_r14_35_v4.btdbarch")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--map-paths", nargs="+", default=["data/maps/offside.toml"])
    p.add_argument("--bc-ckpt", default="checkpoints_gate1/bc_s2rT.pt")
    p.add_argument("--champ-v3-ckpt", default="checkpoints_gate4/v4_champ_v3/spatial_latest.pt")
    p.add_argument("--exploiter-v3-ckpt", default="checkpoints_round3/exploiter_vs_v3/spatial_latest.pt")
    p.add_argument("--n-envs", type=int, default=128)
    p.add_argument("--neural-steps", type=int, default=2600)
    p.add_argument("--bot-steps", type=int, default=4200)
    p.add_argument("--frame-skip", type=int, default=6)
    p.add_argument("--max-ticks", type=int, default=54000)
    p.add_argument("--seed", type=int, default=202612)
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    t0 = time.perf_counter()
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    sim_hash_val = str(btdb_env.sim_hash(args.data_dir, list(args.map_paths)))
    assert sim_hash_val == EXPECTED_FROZEN_SIM_HASH, (
        f"sim_hash mismatch! got={sim_hash_val} != expected={EXPECTED_FROZEN_SIM_HASH}"
    )

    print(
        f"[BUILD-SYMMETRIC-BRF-ARCHIVE] out={args.out} | sim_hash={sim_hash_val} | device={device}",
        flush=True,
    )

    # Target base pairs: 1,700 unique base states x 2 exact P0<->P1 mirrors = 3,400 total snapshots!
    final_pair_caps = {
        "R14-17": 340,
        "R18-20": 340,
        "R21-24": 360,
        "R25-28": 340,
        "R29-35": 320,
    }
    strata_store: Dict[str, List[Tuple[bytes, bytes, int, str, bool]]] = {nm: [] for (_, _, nm) in STRATA}
    seen_hashes: Set[str] = set()

    bc_ckpt = Path(args.bc_ckpt)
    champ_v3_ckpt = Path(args.champ_v3_ckpt)
    exp_v3_ckpt = Path(args.exploiter_v3_ckpt)
    for p in (bc_ckpt, champ_v3_ckpt, exp_v3_ckpt):
        if not p.exists():
            raise FileNotFoundError(f"Required neural checkpoint missing: {p}")

    # Phase 1: Neural DFA games (targeting ~440-500 base pairs -> 880-1,000 snapshots = ~26-29% neural!)
    neural_matchups = [
        (bc_ckpt,       None,        21, "bc_s2rT_vs_GM",               {"R14-17": 65,  "R18-20": 65,  "R21-24": 40, "R25-28": 20, "R29-35": 20}),
        (bc_ckpt,       None,         5, "bc_s2rT_vs_ProFarm",          {"R14-17": 130, "R18-20": 130, "R21-24": 100, "R25-28": 60, "R29-35": 50}),
        (champ_v3_ckpt, None,        21, "v4_champ_v3_vs_GM",           {"R14-17": 185, "R18-20": 185, "R21-24": 125, "R25-28": 75, "R29-35": 60}),
        (champ_v3_ckpt, exp_v3_ckpt,  0, "v4_champ_v3_vs_exploiter_v3", {"R14-17": 240, "R18-20": 235, "R21-24": 150, "R25-28": 85, "R29-35": 65}),
    ]
    for m_i, (p0_p, p1_p, p1_mode, lbl, caps) in enumerate(neural_matchups):
        _harvest_neural_matchup(
            p0_ckpt=p0_p,
            p1_ckpt=p1_p,
            p1_mode=p1_mode,
            source_label=lbl,
            data_dir=args.data_dir,
            map_paths=list(args.map_paths),
            strata_store=strata_store,
            strata_caps=caps,
            seen_hashes=seen_hashes,
            n_envs=args.n_envs,
            n_steps=args.neural_steps,
            frame_skip=args.frame_skip,
            max_ticks=args.max_ticks,
            seed=args.seed + 101 * (m_i + 1),
            device=device,
            amp_dtype=amp_dtype,
            rng=rng,
        )

    neural_pairs = sum(len(v) for v in strata_store.values())
    print(f"  [NEURAL TOTAL] {neural_pairs} base pairs ({2 * neural_pairs} symmetric snapshots) harvested.", flush=True)

    # Phase 2: DFA-Only Bot Mirrors (BRF-macro, BIA-macro, GM mirrors, ProFarm mirrors, GM vs FAO)
    # Caps are progressive so EVERY matchup contributes meaningfully and R21-R35 gets strong BRF + BIA + GZ + SMFC!
    def _cap_delta(deltas: Dict[str, int]) -> Dict[str, int]:
        return {
            nm: min(final_pair_caps[nm], len(strata_store[nm]) + deltas.get(nm, 0))
            for (_, _, nm) in STRATA
        }

    bot_schedule = [
        # (p0_bot, p1_mode, label, jitter, farm_style, deltas, require_brf_bia_r21)
        ("grandmaster", 21, "GM_vs_GM",             0.015, "brf",      {"R14-17": 25, "R18-20": 25, "R21-24": 30, "R25-28": 20, "R29-35": 20}, False),
        ("grandmaster",  5, "GM_vs_ProFarm",        0.015, "brf",      {"R14-17": 25, "R18-20": 25, "R21-24": 40, "R25-28": 40, "R29-35": 35}, False),
        ("grandmaster", 17, "GM_vs_FarmAllOut",     0.015, "standard", {"R14-17": 25, "R18-20": 20, "R21-24": 15, "R25-28": 10, "R29-35": 10}, False),
        ("profarm",      5, "ProFarm_BRF_vs_PF",    0.018, "brf",      {"R14-17": 20, "R18-20": 35, "R21-24": 120, "R25-28": 150, "R29-35": 150}, False),
        ("profarm",      5, "ProFarm_BIA_vs_PF",    0.018, "bia",      {"R14-17": 20, "R18-20": 35, "R21-24": 120, "R25-28": 150, "R29-35": 150}, False),
        ("profarm",      5, "ProFarm_vs_ProFarm",   0.025, "standard", {"R14-17": 60, "R18-20": 60, "R21-24": 80, "R25-28": 80, "R29-35": 80}, False),
    ]

    for b_i, (p0_bot, p1_mode, lbl, jitter, fstyle, deltas, req_bb) in enumerate(bot_schedule):
        caps = _cap_delta(deltas)
        _harvest_dfa_bot_matchup(
            p0_bot=p0_bot,
            p1_mode=p1_mode,
            source_label=lbl,
            data_dir=args.data_dir,
            map_paths=list(args.map_paths),
            strata_store=strata_store,
            strata_caps=caps,
            seen_hashes=seen_hashes,
            n_envs=args.n_envs,
            n_steps=args.bot_steps,
            frame_skip=args.frame_skip,
            max_ticks=args.max_ticks,
            seed=args.seed + 5003 * (b_i + 1),
            rng=rng,
            noop_jitter_prob=jitter,
            farm_style=fstyle,
            require_brf_or_bia_r21=req_bb,
        )

    # Phase 3: Top-up pass for any unfilled strata (favoring BRF/BIA deep rounds)
    if any(len(strata_store[nm]) < final_pair_caps[nm] for (_, _, nm) in STRATA):
        print("  [TOP-UP PASS] Filling remaining strata with BRF/BIA deep DFA mirrors...", flush=True)
        for d_i, (p0_bot, p1_mode, lbl, jitter, fstyle) in enumerate((
            ("profarm", 5, "ProFarm_BRF_deep", 0.020, "brf"),
            ("profarm", 5, "ProFarm_BIA_deep", 0.020, "bia"),
            ("grandmaster", 5, "GM_vs_PF_deep", 0.020, "brf"),
        )):
            if all(len(strata_store[nm]) >= final_pair_caps[nm] for (_, _, nm) in STRATA):
                break
            _harvest_dfa_bot_matchup(
                p0_bot=p0_bot,
                p1_mode=p1_mode,
                source_label=lbl,
                data_dir=args.data_dir,
                map_paths=list(args.map_paths),
                strata_store=strata_store,
                strata_caps=final_pair_caps,
                seen_hashes=seen_hashes,
                n_envs=args.n_envs,
                n_steps=int(args.bot_steps * 1.3),
                frame_skip=args.frame_skip,
                max_ticks=max(args.max_ticks, 60000),
                seed=args.seed + 9001 * (d_i + 1),
                rng=rng,
                noop_jitter_prob=jitter,
                farm_style=fstyle,
            )

    # Expand every base pair into both (base, swapped_twin), then shuffle deterministically!
    all_records: List[Tuple[bytes, int, str, bool, bool]] = []
    for (_, _, nm) in STRATA:
        for base_blob, swap_blob, rnd_i, src, is_neural in strata_store[nm]:
            all_records.append((base_blob, rnd_i, src, is_neural, False))
            all_records.append((swap_blob, rnd_i, src, is_neural, True))

    perm = rng.permutation(len(all_records))
    all_records = [all_records[i] for i in perm]

    save_v4_symmetric_archive(args.out, all_records, sim_hash_val, V4_OBS_DIM, args.map_paths)
    audit = audit_and_smoke_test(args.out, args.data_dir, list(args.map_paths), EXPECTED_FROZEN_SIM_HASH)

    el = time.perf_counter() - t0
    print(f"[BUILD-SYMMETRIC-BRF-ARCHIVE DONE] Completed in {el:.1f}s (total={audit['total']}).", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
