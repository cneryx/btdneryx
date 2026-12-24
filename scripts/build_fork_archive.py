"""
Step 2A — Stratified R1–R35 Replay-Forked State Archive Builder & Loader (`scripts/build_fork_archive.py`).

Archive Binary Format (`BTDBARCHv1`):
  - 10 bytes: ASCII magic `BTDBARCHv1`
  - 4 bytes:  little-endian u32 JSON header length
  - N bytes:  UTF-8 JSON header:
      {
        "magic": "BTDBARCHv1",
        "sim_hash": "<64-hex>",
        "obs_dim": 1030,
        "map_paths": ["data/maps/offside.toml"],
        "buckets": {"R1-5": ..., ..., "R31-35": ...},
        "num_records": K,
        "records_meta": [{"round": r, "source": src, "len": byte_len}, ...]
      }
  - Rest:     zlib-compressed concatenation of `EnvSnapshot.to_bytes()` payloads.

Provides reusable `save_fork_archive(...)` and `load_fork_archive(path, expected_sim_hash=...)`
with hard `sim_hash` verification on load.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import sys
import time
import warnings
import zlib
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

ARCHIVE_MAGIC = b"BTDBARCHv1"

RETIRED_LEAKED_ARCHIVES: Tuple[str, ...] = ("offside_dfa_brf_r14_35_v4.btdbarch",)
RETIRED_LEAKED_ARCHIVE_SHA256S: Tuple[str, ...] = (
    "cb7b70266fb465cecac62aedd7d9ce486030a8bfaebefc5146522555be18d045",
)


def _sha256_file_hex(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def check_fork_archive_not_retired(
    archive_path: str | Path,
    allow_retired: bool = False,
) -> Optional[str]:
    """
    Centralized retired-archive guard (enforced in `load_fork_archive` so BOTH `rl/train_spatial.py`
    and eval harnesses block leaked archives by filename, resolved path, or SHA-256 content hash).
    """
    p = Path(archive_path)
    names_to_check = {p.name}
    try:
        resolved = p.resolve(strict=False)
        names_to_check.add(resolved.name)
    except OSError:
        resolved = p

    hit_reason: Optional[str] = None
    matched_names = sorted(names_to_check.intersection(RETIRED_LEAKED_ARCHIVES))
    if matched_names:
        hit_reason = f"filename={matched_names[0]}"
    elif resolved.is_file():
        digest = _sha256_file_hex(resolved)
        if digest in RETIRED_LEAKED_ARCHIVE_SHA256S:
            hit_reason = f"sha256={digest[:16]}..."

    if hit_reason is not None:
        msg = (
            f"RETIRED ARCHIVE ({hit_reason}): '{archive_path}' had twin-shuffle leakage across "
            f"train/eval and is retired for future training and held-out evals. Future Step 2c "
            f"archives must split by source episode before mirroring and fork neural-only slots."
        )
        if not allow_retired:
            raise ValueError(
                f"{msg} Supply a clean episode-split archive, or pass allow_retired=True strictly "
                f"for historical reproduction."
            )
        warnings.warn(msg, UserWarning, stacklevel=2)
        print(f"[WARN][RETIRED-ARCHIVE] {msg}", file=sys.stderr, flush=True)
        return msg
    return None

ROUND_BUCKETS: Tuple[Tuple[int, int, str], ...] = (
    (1, 5, "R1-5"),
    (6, 10, "R6-10"),
    (11, 15, "R11-15"),
    (16, 20, "R16-20"),
    (21, 25, "R21-25"),
    (26, 30, "R26-30"),
    (31, 35, "R31-35"),
)


def round_to_bucket(r: int) -> Optional[str]:
    for lo, hi, name in ROUND_BUCKETS:
        if lo <= r <= hi:
            return name
    return None


def save_fork_archive(
    out_path: str | Path,
    records: Sequence[Tuple[bytes, int, str]],
    sim_hash: str,
    obs_dim: int,
    map_paths: Sequence[str],
    zlib_level: int = 6,
) -> Dict[str, Any]:
    """Writes a compressed `BTDBARCHv1` fork archive and returns its header dict."""
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    bucket_counts: Dict[str, int] = {name: 0 for (_, _, name) in ROUND_BUCKETS}
    source_counts: Dict[str, int] = defaultdict(int)
    records_meta: List[Dict[str, Any]] = []
    chunks: List[bytes] = []

    for blob, rnd, src in records:
        r_int = int(rnd)
        bname = round_to_bucket(r_int)
        if bname is not None:
            bucket_counts[bname] += 1
        source_counts[str(src)] += 1
        records_meta.append({"round": r_int, "source": str(src), "len": len(blob)})
        chunks.append(blob)

    header: Dict[str, Any] = {
        "magic": ARCHIVE_MAGIC.decode("ascii"),
        "sim_hash": str(sim_hash),
        "obs_dim": int(obs_dim),
        "map_paths": [str(m) for m in map_paths],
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


def read_fork_archive_header(path: str | Path) -> Dict[str, Any]:
    """Reads and validates only the header of a `BTDBARCHv1` archive."""
    with open(path, "rb") as f:
        magic = f.read(len(ARCHIVE_MAGIC))
        if magic != ARCHIVE_MAGIC:
            raise ValueError(f"Invalid fork archive magic in {path}: {magic!r}")
        raw_len = f.read(4)
        if len(raw_len) != 4:
            raise ValueError(f"Truncated fork archive header length in {path}")
        (hdr_len,) = struct.unpack("<I", raw_len)
        hdr_bytes = f.read(hdr_len)
        if len(hdr_bytes) != hdr_len:
            raise ValueError(f"Truncated fork archive header in {path}")
    hdr = json.loads(hdr_bytes.decode("utf-8"))
    if hdr.get("magic") != ARCHIVE_MAGIC.decode("ascii"):
        raise ValueError(f"Header magic mismatch in {path}: {hdr.get('magic')!r}")
    return hdr


def load_fork_archive(
    path: str | Path,
    expected_sim_hash: Optional[str] = None,
    min_round: int = 1,
    max_round: int = 999,
    allow_retired: bool = False,
) -> Tuple[List[Any], Dict[str, Any]]:
    """
    Loads a `BTDBARCHv1` fork archive into `List[btdb_env.EnvSnapshot]`, enforcing retired-archive
    rejection (by name, resolved path, and SHA-256) and hard `sim_hash` verification.
    """
    import btdb_env

    check_fork_archive_not_retired(path, allow_retired=allow_retired)

    with open(path, "rb") as f:
        magic = f.read(len(ARCHIVE_MAGIC))
        if magic != ARCHIVE_MAGIC:
            raise ValueError(f"Invalid fork archive magic in {path}: {magic!r}")
        raw_len = f.read(4)
        if len(raw_len) != 4:
            raise ValueError(f"Truncated fork archive header length in {path}")
        (hdr_len,) = struct.unpack("<I", raw_len)
        hdr_bytes = f.read(hdr_len)
        if len(hdr_bytes) != hdr_len:
            raise ValueError(f"Truncated fork archive header in {path}")
        comp_payload = f.read()

    hdr = json.loads(hdr_bytes.decode("utf-8"))
    if hdr.get("magic") != ARCHIVE_MAGIC.decode("ascii"):
        raise ValueError(f"Header magic mismatch in {path}: {hdr.get('magic')!r}")

    if expected_sim_hash is not None and str(hdr.get("sim_hash", "")) != str(expected_sim_hash):
        raise ValueError(
            f"Fork archive sim_hash mismatch for {path}: "
            f"archive={hdr.get('sim_hash')} != env={expected_sim_hash}"
        )

    payload = zlib.decompress(comp_payload)
    snaps: List[Any] = []
    off = 0
    for meta in hdr["records_meta"]:
        blen = int(meta["len"])
        rnd = int(meta["round"])
        chunk = payload[off : off + blen]
        off += blen
        if len(chunk) != blen:
            raise ValueError(f"Truncated snapshot record in {path} at offset {off}")
        if min_round <= rnd <= max_round:
            snaps.append(btdb_env.EnvSnapshot.from_bytes(chunk))

    if off != len(payload):
        raise ValueError(f"Fork archive payload length mismatch in {path}: consumed {off} != {len(payload)}")

    return snaps, hdr


# ---- Harvesting Helpers ----


def _harvest_bot_matchup(
    data_dir: str,
    map_paths: List[str],
    p0_bot: str,
    p1_mode: int,
    source_label: str,
    bucket_store: Dict[str, List[Tuple[bytes, int, str]]],
    bucket_caps: Dict[str, int],
    n_envs: int,
    n_steps: int,
    frame_skip: int,
    max_ticks: int,
    rng: np.random.Generator,
) -> Dict[str, int]:
    """Runs batched DFA bot vs scripted bot games and harvests diverse per-round snapshots."""
    import btdb_env

    use_gm = p0_bot == "grandmaster"
    use_pf = p0_bot == "profarm"
    env = btdb_env.VecOffsideEnv(
        data_dir, n_envs, frame_skip, max_ticks, p1_mode, 0.0, False, map_paths, 0, True, False
    )

    obs_dim = int(btdb_env.V4_OBS_DIM)
    num_types = int(btdb_env.SPATIAL_NUM_TYPES)
    obs0 = np.empty((n_envs, obs_dim), dtype=np.uint16)
    tm0 = np.empty((n_envs, num_types), dtype=np.bool_)
    rew = np.empty((n_envs,), dtype=np.float32)
    done = np.empty((n_envs,), dtype=np.float32)
    rnd = np.empty((n_envs,), dtype=np.int32)
    win = np.empty((n_envs,), dtype=np.int32)

    env.reset_spatial_into_bf16(obs0, tm0)
    last_cap_round = np.zeros((n_envs,), dtype=np.int32)
    added: Dict[str, int] = defaultdict(int)
    max_r_seen = 1

    # Stagger capture tick offset per env so snapshots span early/mid/late within each round
    env_phase = rng.integers(0, 6, size=n_envs)

    for step in range(n_steps):
        at, ac, af, _fm = env.expert_greedy_spatial_actions(use_profarm=use_pf, use_grandmaster=use_gm)
        env.step_spatial_into_bf16(at, ac, af, None, None, None, obs0, tm0, None, rew, done, rnd, win)

        d_mask = done > 0.5
        if d_mask.any():
            last_cap_round[d_mask] = 0

        cur_max = int(rnd.max())
        if cur_max > max_r_seen:
            max_r_seen = cur_max

        # Inspect active envs periodically (always check R21+ every step to capture rare late rounds!)
        for i in range(n_envs):
            if d_mask[i]:
                continue
            r = int(rnd[i])
            if r <= last_cap_round[i]:
                continue
            bname = round_to_bucket(r)
            if bname is None:
                continue
            cap = bucket_caps.get(bname, 0)
            if len(bucket_store[bname]) >= cap:
                continue
            # For R1-R15, sample on staggered phase to spread across ticks inside each round
            if r <= 15 and ((step + int(env_phase[i])) % 3 != 0):
                continue
            # Verify live slot round before cloning
            snap_r = int(env.snapshot_env_round(i))
            b_exact = round_to_bucket(snap_r)
            if b_exact is None or len(bucket_store[b_exact]) >= bucket_caps.get(b_exact, 0):
                continue
            snap = env.snapshot_env(i)
            bucket_store[b_exact].append((bytes(snap.to_bytes()), int(snap.round), source_label))
            added[b_exact] += 1
            last_cap_round[i] = snap_r

    print(
        f"  [HARVEST] {source_label:22s} | max_R={max_r_seen:2d} | added="
        + " ".join(f"{name}:{added.get(name, 0)}" for (_, _, name) in ROUND_BUCKETS),
        flush=True,
    )
    return dict(added)


def _harvest_v5_selfplay(
    ckpt_path: Path,
    data_dir: str,
    map_paths: List[str],
    p1_mode: int,
    source_label: str,
    bucket_store: Dict[str, List[Tuple[bytes, int, str]]],
    bucket_caps: Dict[str, int],
    n_envs: int,
    n_steps: int,
    frame_skip: int,
    max_ticks: int,
    sim2real: bool,
    rng: np.random.Generator,
) -> Dict[str, int]:
    """Runs V5 `oracle_ptr` neural checkpoint (self-play or vs scripted bot) to harvest chaotic early-mid states."""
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
        build_sim2real_obs_mask,
        load_v5_model,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    model, _ = load_v5_model(str(ckpt_path), device)
    model = model.to(device=device, dtype=amp_dtype).eval()
    place_mode = model.spatial_arch
    if place_mode != "oracle_ptr":
        raise ValueError(f"Expected oracle_ptr checkpoint for harvest, got {place_mode}")

    env = btdb_env.VecOffsideEnv(
        data_dir, n_envs, frame_skip, max_ticks, p1_mode, 0.0, False, map_paths, 0, True, False
    )
    is_sp = p1_mode == 0

    bit_masks_64 = _make_bit_masks_64(device)
    bit_masks_24 = _make_bit_masks_24(device)
    bit_masks_16 = _make_bit_masks_16(device)
    s2r_mask = build_sim2real_obs_mask(V5_OBS_DIM, device, amp_dtype) if sim2real else None

    with torch.no_grad():
        cf_np, cxy_np = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
        oracle_keys = model.encode_oracle_static_keys(torch.from_numpy(cf_np).to(device, dtype=amp_dtype))
        cand_xy_g = torch.from_numpy(cxy_np).to(device, dtype=torch.float32)

    obs0 = np.empty((n_envs, V5_OBS_DIM), dtype=np.uint16)
    tm0 = np.empty((n_envs, V5_NUM_TYPES), dtype=np.bool_)
    pm0 = np.empty((n_envs, V5_NUM_PTR_TYPES), dtype=np.uint32)
    cand0 = np.empty((n_envs, 3, 2), dtype=np.uint64)
    obs1 = np.empty((n_envs, V5_OBS_DIM), dtype=np.uint16) if is_sp else None
    tm1 = np.empty((n_envs, V5_NUM_TYPES), dtype=np.bool_) if is_sp else None
    pm1 = np.empty((n_envs, V5_NUM_PTR_TYPES), dtype=np.uint32) if is_sp else None
    cand1 = np.empty((n_envs, 3, 2), dtype=np.uint64) if is_sp else None
    rew = np.empty((n_envs,), dtype=np.float32)
    done = np.empty((n_envs,), dtype=np.float32)
    rnd = np.empty((n_envs,), dtype=np.int32)
    win = np.empty((n_envs,), dtype=np.int32)
    aw0 = np.ones((n_envs,), dtype=np.uint8)
    dt0 = np.ones((n_envs,), dtype=np.uint8)
    aw1 = np.ones((n_envs,), dtype=np.uint8) if is_sp else None
    dt1 = np.ones((n_envs,), dtype=np.uint8) if is_sp else None
    mids = np.empty((n_envs,), dtype=np.int64)

    env.reset_v5_into_bf16(
        obs0, tm0, pm0,
        place_mode="oracle_ptr",
        cand_bits_p0=cand0,
        obs_p1=obs1,
        type_mask_p1=tm1,
        ptr_mask_p1=pm1,
        cand_bits_p1=cand1,
        map_ids=mids,
    )
    h0 = model.init_hidden(n_envs, device, dtype=amp_dtype)
    h1 = model.init_hidden(n_envs, device, dtype=amp_dtype) if is_sp else None

    last_cap_round = np.zeros((n_envs,), dtype=np.int32)
    added: Dict[str, int] = defaultdict(int)
    max_r_seen = 1
    env_phase = rng.integers(0, 5, size=n_envs)

    with torch.no_grad():
        for step in range(n_steps):
            o0_g = torch.from_numpy(obs0).view(torch.bfloat16).to(device, dtype=amp_dtype)
            if s2r_mask is not None:
                o0_g = o0_g * s2r_mask
            tm0_g = torch.from_numpy(tm0).to(device)
            pm0_g = torch.from_numpy(pm0.view(np.int32)).to(device)
            pb0_g = torch.from_numpy(cand0.view(np.int64)).to(device)
            mi_g = torch.from_numpy(mids).to(device)
            aw0_g = torch.from_numpy(aw0 > 0).to(device)

            out0 = act_v5_batch(
                model=model, env=env, player_idx=0, env_indices_np=None,
                obs_actor_gpu=o0_g, obs_priv_gpu=None,
                tmask_gpu=tm0_g, pmask_gpu=pm0_g, place_bits_gpu=pb0_g, map_ids_gpu=mi_g,
                awake_mask_gpu=aw0_g, h=h0, hc=None,
                bit_masks_64=bit_masks_64, bit_masks_24=bit_masks_24, bit_masks_16=bit_masks_16,
                oracle_static_keys=oracle_keys, oracle_cand_xy=cand_xy_g,
                greedy=False, compute_logp=False, amp_dtype=amp_dtype,
            )
            h0 = out0["h"]

            at1 = a11 = a21 = None
            if is_sp:
                o1_g = torch.from_numpy(obs1).view(torch.bfloat16).to(device, dtype=amp_dtype)
                if s2r_mask is not None:
                    o1_g = o1_g * s2r_mask
                tm1_g = torch.from_numpy(tm1).to(device)
                pm1_g = torch.from_numpy(pm1.view(np.int32)).to(device)
                pb1_g = torch.from_numpy(cand1.view(np.int64)).to(device)
                aw1_g = torch.from_numpy(aw1 > 0).to(device)
                out1 = act_v5_batch(
                    model=model, env=env, player_idx=1, env_indices_np=None,
                    obs_actor_gpu=o1_g, obs_priv_gpu=None,
                    tmask_gpu=tm1_g, pmask_gpu=pm1_g, place_bits_gpu=pb1_g, map_ids_gpu=mi_g,
                    awake_mask_gpu=aw1_g, h=h1, hc=None,
                    bit_masks_64=bit_masks_64, bit_masks_24=bit_masks_24, bit_masks_16=bit_masks_16,
                    oracle_static_keys=oracle_keys, oracle_cand_xy=cand_xy_g,
                    greedy=False, compute_logp=False, amp_dtype=amp_dtype,
                )
                h1 = out1["h"]
                at1, a11, a21 = out1["at_np"], out1["arg1_np"], out1["arg2_np"]

            env.step_v5_into_bf16(
                out0["at_np"], out0["arg1_np"], out0["arg2_np"],
                at1, a11, a21,
                obs0, tm0, pm0, rew, done, rnd, win, aw0, dt0,
                place_mode="oracle_ptr",
                cand_bits_p0=cand0,
                obs_p1=obs1, type_mask_p1=tm1, ptr_mask_p1=pm1, cand_bits_p1=cand1,
                awake_p1=aw1, dt_p1=dt1, map_ids=mids,
            )

            d_mask = done > 0.5
            if d_mask.any():
                d_gpu = torch.from_numpy(d_mask).to(device)
                h0[:, d_gpu, :] = 0.0
                if h1 is not None:
                    h1[:, d_gpu, :] = 0.0
                last_cap_round[d_mask] = 0

            cur_max = int(rnd.max())
            if cur_max > max_r_seen:
                max_r_seen = cur_max

            for i in range(n_envs):
                if d_mask[i]:
                    continue
                r = int(rnd[i])
                if r <= last_cap_round[i]:
                    continue
                bname = round_to_bucket(r)
                if bname is None or len(bucket_store[bname]) >= bucket_caps.get(bname, 0):
                    continue
                if r <= 15 and ((step + int(env_phase[i])) % 2 != 0):
                    continue
                snap_r = int(env.snapshot_env_round(i))
                b_exact = round_to_bucket(snap_r)
                if b_exact is None or len(bucket_store[b_exact]) >= bucket_caps.get(b_exact, 0):
                    continue
                snap = env.snapshot_env(i)
                bucket_store[b_exact].append((bytes(snap.to_bytes()), int(snap.round), source_label))
                added[b_exact] += 1
                last_cap_round[i] = snap_r

    print(
        f"  [HARVEST] {source_label:22s} | max_R={max_r_seen:2d} | added="
        + " ".join(f"{name}:{added.get(name, 0)}" for (_, _, name) in ROUND_BUCKETS),
        flush=True,
    )
    return dict(added)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build stratified R1–R35 replay-forked state archive (.btdbarch)")
    p.add_argument("--out", default="data/fork_archives/offside_r1_35.btdbarch")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--map-paths", nargs="+", default=["data/maps/offside.toml"])
    p.add_argument("--neural-ckpt", default="checkpoints_step1_ab/arm_a_oracle_ptr/latest.pt")
    p.add_argument("--target-per-bucket", type=int, default=650)
    p.add_argument("--n-envs", type=int, default=128)
    p.add_argument("--bot-steps", type=int, default=4200)
    p.add_argument("--neural-steps", type=int, default=1200)
    p.add_argument("--frame-skip", type=int, default=6)
    p.add_argument("--max-ticks", type=int, default=42000)
    p.add_argument("--sim2real", action="store_true", default=True)
    p.add_argument("--seed", type=int, default=2026)
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    import btdb_env

    args = parse_args(argv)
    t0 = time.perf_counter()
    rng = np.random.default_rng(args.seed)

    sim_hash_val = str(btdb_env.sim_hash(args.data_dir, list(args.map_paths)))
    obs_dim = int(btdb_env.V5_OBS_DIM)
    target = int(args.target_per_bucket)

    print(
        f"[BUILD-FORK-ARCHIVE] out={args.out} | target_per_bucket={target} | "
        f"sim_hash={sim_hash_val[:16]}... | max_ticks={args.max_ticks}",
        flush=True,
    )

    bucket_store: Dict[str, List[Tuple[bytes, int, str]]] = {name: [] for (_, _, name) in ROUND_BUCKETS}

    # Phase 1: Neural V5 self-play + vs ProFarm for realistic early-to-mid chaos (R1-R20)
    ckpt_p = Path(args.neural_ckpt)
    if ckpt_p.exists():
        # Allocate ~35% of early/mid buckets to neural self-play & neural-vs-ProFarm
        sp_caps = {
            "R1-5": int(target * 0.35),
            "R6-10": int(target * 0.35),
            "R11-15": int(target * 0.30),
            "R16-20": int(target * 0.25),
            "R21-25": target,
            "R26-30": target,
            "R31-35": target,
        }
        _harvest_v5_selfplay(
            ckpt_p, args.data_dir, list(args.map_paths), 0, "v5_oracle_sp",
            bucket_store, sp_caps, args.n_envs, args.neural_steps, args.frame_skip,
            args.max_ticks, args.sim2real, rng,
        )
        sp_pf_caps = {
            "R1-5": int(target * 0.50),
            "R6-10": int(target * 0.50),
            "R11-15": int(target * 0.45),
            "R16-20": int(target * 0.40),
            "R21-25": target,
            "R26-30": target,
            "R31-35": target,
        }
        _harvest_v5_selfplay(
            ckpt_p, args.data_dir, list(args.map_paths), 5, "v5_oracle_vs_ProF",
            bucket_store, sp_pf_caps, args.n_envs, args.neural_steps, args.frame_skip,
            args.max_ticks, args.sim2real, rng,
        )
    else:
        print(f"  [WARN] neural-ckpt not found ({ckpt_p}); harvesting DFA bot matchups only.", flush=True)

    # Phase 2: Long macro DFA-vs-DFA and DFA-vs-Meta matchups (reach R26-R35 naturally!)
    matchups = [
        ("grandmaster", 5,  "GM_vs_ProFarm"),
        ("profarm",     5,  "ProFarm_vs_ProFarm"),
        ("profarm",     17, "ProFarm_vs_FAO"),
        ("grandmaster", 14, "GM_vs_NIV"),
        ("grandmaster", 12, "GM_vs_HFI"),
        ("grandmaster", 21, "GM_vs_GM"),
        ("profarm",     14, "ProFarm_vs_NIV"),
        ("profarm",     12, "ProFarm_vs_HFI"),
    ]
    n_m = len(matchups)
    for m_idx, (p0_bot, p1_mode, lbl) in enumerate(matchups):
        # Progressively lift bucket caps across matchups so every matchup contributes (including R21-30!)
        frac = 0.50 + 0.50 * float(m_idx + 1) / float(n_m)
        late_cap = int(target * 0.55) if lbl == "ProFarm_vs_ProFarm" else target
        caps = {
            "R1-5": min(target, int(math.ceil(target * frac))),
            "R6-10": min(target, int(math.ceil(target * frac))),
            "R11-15": min(target, int(math.ceil(target * frac))),
            "R16-20": min(target, int(math.ceil(target * frac))),
            "R21-25": late_cap,
            "R26-30": late_cap,
            "R31-35": target,
        }
        _harvest_bot_matchup(
            args.data_dir, list(args.map_paths), p0_bot, p1_mode, lbl,
            bucket_store, caps, args.n_envs, args.bot_steps, args.frame_skip,
            args.max_ticks, rng,
        )

    # Extra late-game harvesting pass if R26-30 or R31-35 are still below target
    if len(bucket_store["R26-30"]) < target or len(bucket_store["R31-35"]) < target:
        print("  [HARVEST] Running extra deep-round pass for R26-35...", flush=True)
        full_caps = {name: target for (_, _, name) in ROUND_BUCKETS}
        for p0_bot, p1_mode, lbl in (
            ("grandmaster", 14, "GM_vs_NIV_deep"),
            ("grandmaster", 12, "GM_vs_HFI_deep"),
            ("grandmaster", 5,  "GM_vs_ProFarm_deep"),
            ("profarm",     14, "ProFarm_vs_NIV_deep"),
        ):
            if len(bucket_store["R26-30"]) >= target and len(bucket_store["R31-35"]) >= target:
                break
            _harvest_bot_matchup(
                args.data_dir, list(args.map_paths), p0_bot, p1_mode, lbl,
                bucket_store, full_caps, args.n_envs, int(args.bot_steps * 1.5), args.frame_skip,
                max(args.max_ticks, 54000), rng,
            )

    # Flatten & shuffle
    all_records: List[Tuple[bytes, int, str]] = []
    for (_, _, name) in ROUND_BUCKETS:
        recs = bucket_store[name]
        if len(recs) > target:
            sel = rng.choice(len(recs), size=target, replace=False)
            recs = [recs[i] for i in sel]
        all_records.extend(recs)

    perm = rng.permutation(len(all_records))
    all_records = [all_records[i] for i in perm]

    hdr = save_fork_archive(args.out, all_records, sim_hash_val, obs_dim, args.map_paths)
    # Hard self-check reload
    snaps_check, hdr_check = load_fork_archive(args.out, expected_sim_hash=sim_hash_val)
    assert len(snaps_check) == len(all_records), "Reload count mismatch!"

    sz_mb = Path(args.out).stat().st_size / (1024.0 * 1024.0)
    el = time.perf_counter() - t0
    print(f"\n[BUILD-FORK-ARCHIVE DONE] {args.out} ({sz_mb:.2f} MB, {len(snaps_check)} snapshots) in {el:.1f}s")
    print("  Per-bucket counts:")
    for (_, _, name) in ROUND_BUCKETS:
        print(f"    {name:8s}: {hdr_check['buckets'][name]:5d}")
    print(f"  Sources: {hdr_check['sources']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
