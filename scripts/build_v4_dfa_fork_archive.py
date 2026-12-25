"""
Gate 4 — Strictly Deduplicated, 100% DFA-Only Late-Game Fork Archive Builder
(`scripts/build_v4_dfa_fork_archive.py`).

Produces a `BTDBARCHv1` archive (`data/fork_archives/offside_dfa_r15_35_v3.btdbarch`)
compatible with `scripts.build_fork_archive.load_fork_archive(...)` and `VecOffsideEnv.set_fork_archive(...)`:
  - Deduplicates strictly by SHA-256 of the inner `MatchStateSnapshot` bytes (excluding outer
    `EnvSnapshot` metadata/rng_state!), asserting `unique_inner_states == total_states`.
  - 100% DFA-only: ZERO non-DFA meta bots (no NIV/HFI/NFI/TFW/NFM/CBM contamination).
  - >=30% neural DFA snapshots from Gate 3B v4 champions (`v4_s101`, `v4_s202`, `v4_s303`)
    plus deep late-game DFA bot mirrors (`Grandmaster`, `ProFarm`, `FarmAllOut`).
  - Stratified across R14-17, R18-20, R21-24, R25-28, R29-35.
  - Verifies exact `sim_hash == c582b611306ca3bf418d34dbd9ce485d7a9545d67c9a990f2fbcfbf752cf8228`.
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

GATE4_STRATA: Tuple[Tuple[int, int, str], ...] = (
    (14, 17, "R14-17"),
    (18, 20, "R18-20"),
    (21, 24, "R21-24"),
    (25, 28, "R25-28"),
    (29, 35, "R29-35"),
)


def round_to_stratum(r: int) -> Optional[str]:
    for lo, hi, name in GATE4_STRATA:
        if lo <= r <= hi:
            return name
    return None


def extract_inner_state_bytes(blob: bytes) -> bytes:
    """Extracts the raw `MatchStateSnapshot` payload from `EnvSnapshot.to_bytes()`, excluding outer rng_state/meta."""
    if len(blob) < 33 or blob[: len(ENV_SNAP_MAGIC)] != ENV_SNAP_MAGIC:
        raise ValueError(f"Invalid EnvSnapshot header/magic (len={len(blob)})")
    (slug_len,) = struct.unpack_from("<I", blob, 29)
    off = 33 + slug_len
    if off >= len(blob):
        raise ValueError(f"Truncated EnvSnapshot payload (off={off}, len={len(blob)})")
    return blob[off:]


def inner_state_sha256(blob: bytes) -> str:
    return hashlib.sha256(extract_inner_state_bytes(blob)).hexdigest()


def _try_capture_env(
    env: Any,
    idx: int,
    source_label: str,
    is_neural: bool,
    strata_store: Dict[str, List[Tuple[bytes, int, str, bool]]],
    strata_caps: Dict[str, int],
    seen_hashes: Set[str],
    added: Dict[str, int],
    dup_skips: List[int],
) -> Optional[int]:
    snap_r = int(env.snapshot_env_round(idx))
    sname = round_to_stratum(snap_r)
    if sname is None:
        return None
    if len(strata_store[sname]) >= strata_caps.get(sname, 0):
        return None
    snap = env.snapshot_env(idx)
    blob = bytes(snap.to_bytes())
    h = inner_state_sha256(blob)
    if h in seen_hashes:
        dup_skips[0] += 1
        return None
    seen_hashes.add(h)
    strata_store[sname].append((blob, int(snap.round), source_label, is_neural))
    added[sname] += 1
    return int(snap.round)


@torch.no_grad()
def _harvest_v4_neural_matchup(
    p0_ckpt: Path,
    p1_ckpt: Optional[Path],
    p1_mode: int,
    source_label: str,
    data_dir: str,
    map_paths: List[str],
    strata_store: Dict[str, List[Tuple[bytes, int, str, bool]]],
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
    """Harvests strictly deduplicated R14-35 DFA states from v4 neural vs neural or v4 neural vs DFA bot."""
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
    dup_skips = [0]
    max_r_seen = 1

    for step in range(n_steps):
        if all(len(strata_store[nm]) >= strata_caps.get(nm, 0) for (_, _, nm) in GATE4_STRATA):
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

        # Candidate active envs in R14..R35
        cand = np.flatnonzero((~d_mask) & (rnd >= 14) & (rnd <= 35))
        if cand.size > 0:
            for i in cand:
                r = int(rnd[i])
                sname = round_to_stratum(r)
                if sname is None or len(strata_store[sname]) >= strata_caps.get(sname, 0):
                    continue
                # Capture once per round (or every >=24 steps for rare R25+ rounds to get mid-round diversity)
                if r <= 24:
                    if r <= last_cap_round[i]:
                        continue
                    if (step + int(env_phase[i])) % 4 != 0:
                        continue
                else:
                    if r <= last_cap_round[i] and (step - int(last_cap_step[i])) < 24:
                        continue
                cap_r = _try_capture_env(
                    env, int(i), source_label, True, strata_store, strata_caps, seen_hashes, added, dup_skips
                )
                if cap_r is not None:
                    last_cap_round[i] = cap_r
                    last_cap_step[i] = step

    print(
        f"  [NEURAL] {source_label:24s} | max_R={max_r_seen:2d} | dups={dup_skips[0]:4d} | "
        + " ".join(f"{nm}:{added.get(nm, 0)}" for (_, _, nm) in GATE4_STRATA),
        flush=True,
    )
    return dict(added)


def _harvest_dfa_bot_matchup(
    p0_bot: str,
    p1_mode: int,
    source_label: str,
    data_dir: str,
    map_paths: List[str],
    strata_store: Dict[str, List[Tuple[bytes, int, str, bool]]],
    strata_caps: Dict[str, int],
    seen_hashes: Set[str],
    n_envs: int,
    n_steps: int,
    frame_skip: int,
    max_ticks: int,
    seed: int,
    rng: np.random.Generator,
    noop_jitter_prob: float = 0.015,
) -> Dict[str, int]:
    """Harvests strictly deduplicated R14-35 DFA-only bot mirror states (zero non-DFA meta bots!)."""
    use_gm = p0_bot == "grandmaster"
    use_pf = p0_bot == "profarm"
    assert use_gm or use_pf, f"Only DFA bots allowed, got {p0_bot}"
    assert p1_mode in (5, 17, 19, 21), f"Only DFA P1 modes (5/17/19/21) allowed, got {p1_mode}"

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
    last_cap_round = np.zeros((n_envs,), dtype=np.int32)
    last_cap_step = np.full((n_envs,), -100, dtype=np.int32)
    env_phase = rng.integers(0, 12, size=n_envs)
    added: Dict[str, int] = defaultdict(int)
    dup_skips = [0]
    max_r_seen = 1

    for step in range(n_steps):
        if all(len(strata_store[nm]) >= strata_caps.get(nm, 0) for (_, _, nm) in GATE4_STRATA):
            break

        at, ac, af, _fm = env.expert_greedy_spatial_actions(use_profarm=use_pf, use_grandmaster=use_gm)
        # Tiny natural reaction-timing jitter (1-2% 0.3s delay on P0) breaks deterministic bot lockstep
        # so every parallel mirror diverges organically into unique board states!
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
                cap_r = _try_capture_env(
                    env, int(i), source_label, False, strata_store, strata_caps, seen_hashes, added, dup_skips
                )
                if cap_r is not None:
                    last_cap_round[i] = cap_r
                    last_cap_step[i] = step

    print(
        f"  [BOT   ] {source_label:24s} | max_R={max_r_seen:2d} | dups={dup_skips[0]:4d} | "
        + " ".join(f"{nm}:{added.get(nm, 0)}" for (_, _, nm) in GATE4_STRATA),
        flush=True,
    )
    return dict(added)


def save_v3_archive(
    out_path: str | Path,
    records: Sequence[Tuple[bytes, int, str, bool]],
    sim_hash: str,
    obs_dim: int,
    map_paths: Sequence[str],
    zlib_level: int = 6,
) -> Dict[str, Any]:
    """Saves `BTDBARCHv1`-compatible archive with Gate 4 strata + dedup provenance metadata."""
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    bucket_counts: Dict[str, int] = {name: 0 for (_, _, name) in ROUND_BUCKETS}
    strata_counts: Dict[str, int] = {name: 0 for (_, _, name) in GATE4_STRATA}
    source_counts: Dict[str, int] = defaultdict(int)
    neural_count = 0
    records_meta: List[Dict[str, Any]] = []
    chunks: List[bytes] = []

    for blob, rnd, src, is_neural in records:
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
        records_meta.append({"round": r_int, "source": str(src), "neural": bool(is_neural), "len": len(blob)})
        chunks.append(blob)

    header: Dict[str, Any] = {
        "magic": ARCHIVE_MAGIC.decode("ascii"),
        "sim_hash": str(sim_hash),
        "obs_dim": int(obs_dim),
        "map_paths": [str(m) for m in map_paths],
        "dfa_only": True,
        "dedup_key": "sha256(inner_MatchStateSnapshot_bytes)",
        "unique_inner_states": len(records_meta),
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


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build strictly deduplicated DFA-only R15-R35 fork archive")
    p.add_argument("--out", default="data/fork_archives/offside_dfa_r15_35_v3.btdbarch")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--map-paths", nargs="+", default=["data/maps/offside.toml"])
    p.add_argument("--s101-ckpt", default="checkpoints_gate3b/v4_s101/spatial_latest.pt")
    p.add_argument("--s202-ckpt", default="checkpoints_gate3b/v4_s202/spatial_latest.pt")
    p.add_argument("--s303-ckpt", default="checkpoints_gate3b/v4_s303/spatial_latest.pt")
    p.add_argument("--n-envs", type=int, default=128)
    p.add_argument("--neural-steps", type=int, default=2600)
    p.add_argument("--bot-steps", type=int, default=4500)
    p.add_argument("--frame-skip", type=int, default=6)
    p.add_argument("--max-ticks", type=int, default=48000)
    p.add_argument("--seed", type=int, default=202604)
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
        f"[BUILD-V4-DFA-ARCHIVE] out={args.out} | sim_hash={sim_hash_val} | device={device}",
        flush=True,
    )

    # Target totals (~2,750 unique inner states stratified across R14-17, R18-20, R21-24, R25-28, R29-35)
    final_caps = {
        "R14-17": 550,
        "R18-20": 600,
        "R21-24": 600,
        "R25-28": 550,
        "R29-35": 450,
    }
    strata_store: Dict[str, List[Tuple[bytes, int, str, bool]]] = {nm: [] for (_, _, nm) in GATE4_STRATA}
    seen_hashes: Set[str] = set()

    s101 = Path(args.s101_ckpt)
    s202 = Path(args.s202_ckpt)
    s303 = Path(args.s303_ckpt)
    for p in (s101, s202, s303):
        if not p.exists():
            raise FileNotFoundError(f"Required Gate 3B checkpoint missing: {p}")

    # Phase 1: Neural DFA games (>=35% of archive, targeting ~1,000+ neural snapshots!)
    neural_matchups = [
        (s101, s303, 0,  "v4_s101_vs_v4_s303",  {"R14-17": 135, "R18-20": 145, "R21-24": 150, "R25-28": 150, "R29-35": 200}),
        (s101, None, 21, "v4_s101_vs_GM",       {"R14-17": 265, "R18-20": 285, "R21-24": 260, "R25-28": 250, "R29-35": 300}),
        (s303, None, 5,  "v4_s303_vs_ProFarm",  {"R14-17": 395, "R18-20": 425, "R21-24": 360, "R25-28": 350, "R29-35": 350}),
        (s202, s101, 0,  "v4_s202_vs_v4_s101",  {"R14-17": 500, "R18-20": 540, "R21-24": 450, "R25-28": 400, "R29-35": 400}),
    ]
    for m_i, (p0_p, p1_p, p1_mode, lbl, caps) in enumerate(neural_matchups):
        _harvest_v4_neural_matchup(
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

    neural_so_far = sum(len(v) for v in strata_store.values())
    print(f"  [NEURAL TOTAL] {neural_so_far} unique inner states harvested across neural DFA games.", flush=True)

    # Phase 2: Deep Late-Game DFA-Only Bot Mirrors (pushing deep into R20-R35 MOAB/BFB/ZOMG!)
    bot_matchups = [
        ("grandmaster", 5,  "GM_vs_ProFarm",      0.015),
        ("profarm",     17, "ProFarm_vs_FAO",     0.015),
        ("grandmaster", 21, "GM_vs_GM",           0.015),
        ("profarm",     5,  "ProFarm_vs_ProFarm", 0.025),
    ]
    for b_i, (p0_bot, p1_mode, lbl, jitter) in enumerate(bot_matchups):
        # Progressive ceiling so each bot mirror contributes proportionally
        frac = float(b_i + 1) / float(len(bot_matchups))
        caps = {
            nm: min(
                final_caps[nm],
                len(strata_store[nm]) + max(50, int((final_caps[nm] - len(strata_store[nm])) * (0.45 + 0.55 * frac))),
            )
            for (_, _, nm) in GATE4_STRATA
        }
        # Always allow full cap on R25-28 & R29-35 so we never drop rare late-game ZOMG snapshots
        caps["R25-28"] = final_caps["R25-28"]
        caps["R29-35"] = final_caps["R29-35"]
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
        )

    # Phase 3: Extra deep-round pass if R25-28 or R29-35 are still below target
    if len(strata_store["R25-28"]) < final_caps["R25-28"] or len(strata_store["R29-35"]) < final_caps["R29-35"]:
        print("  [DEEP PASS] Harvesting additional R25-35 DFA bot mirror states...", flush=True)
        for d_i, (p0_bot, p1_mode, lbl, jitter) in enumerate((
            ("grandmaster", 21, "GM_vs_GM_deep",           0.020),
            ("grandmaster", 5,  "GM_vs_ProFarm_deep",      0.020),
            ("profarm",     5,  "ProFarm_vs_ProFarm_deep", 0.030),
        )):
            if len(strata_store["R25-28"]) >= final_caps["R25-28"] and len(strata_store["R29-35"]) >= final_caps["R29-35"]:
                break
            _harvest_dfa_bot_matchup(
                p0_bot=p0_bot,
                p1_mode=p1_mode,
                source_label=lbl,
                data_dir=args.data_dir,
                map_paths=list(args.map_paths),
                strata_store=strata_store,
                strata_caps=final_caps,
                seen_hashes=seen_hashes,
                n_envs=args.n_envs,
                n_steps=int(args.bot_steps * 1.4),
                frame_skip=args.frame_skip,
                max_ticks=max(args.max_ticks, 60000),
                seed=args.seed + 9001 * (d_i + 1),
                rng=rng,
                noop_jitter_prob=jitter,
            )

    # Flatten & shuffle
    all_records: List[Tuple[bytes, int, str, bool]] = []
    for (_, _, nm) in GATE4_STRATA:
        all_records.extend(strata_store[nm])
    perm = rng.permutation(len(all_records))
    all_records = [all_records[i] for i in perm]

    hdr = save_v3_archive(args.out, all_records, sim_hash_val, V4_OBS_DIM, args.map_paths)

    # Hard reload & strict deduplication + sim_hash + neural-fraction assertions!
    snaps_check, hdr_check = load_fork_archive(args.out, expected_sim_hash=EXPECTED_FROZEN_SIM_HASH)
    total_states = len(snaps_check)
    reloaded_hashes = {inner_state_sha256(bytes(s.to_bytes())) for s in snaps_check}
    unique_inner_states = len(reloaded_hashes)
    assert total_states == len(all_records), f"Reload count mismatch: {total_states} != {len(all_records)}"
    assert unique_inner_states == total_states, (
        f"DEDUP FAILED! unique_inner_states={unique_inner_states} != total_states={total_states}"
    )
    assert hdr_check["sim_hash"] == EXPECTED_FROZEN_SIM_HASH
    neural_frac = float(hdr_check["neural_frac"])
    assert total_states >= 2000, f"Expected >=2000 unique states, got {total_states}"
    assert neural_frac >= 0.30, f"Expected >=30% neural states, got {100.0 * neural_frac:.2f}%"

    sz_mb = Path(args.out).stat().st_size / (1024.0 * 1024.0)
    el = time.perf_counter() - t0
    print(
        f"\n[BUILD-V4-DFA-ARCHIVE VERIFIED] {args.out} ({sz_mb:.2f} MB) in {el:.1f}s\n"
        f"  sim_hash            : {hdr_check['sim_hash']}\n"
        f"  total_states        : {total_states}\n"
        f"  unique_inner_states : {unique_inner_states} (100.0% unique!)\n"
        f"  neural_records      : {hdr_check['neural_records']} ({100.0 * neural_frac:.1f}%)\n"
        f"  strata              : {hdr_check['strata']}\n"
        f"  sources             : {hdr_check['sources']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
