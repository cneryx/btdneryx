"""
Held-out Bucket A/B/C Retention Probe for R11 Phase 2b (`scripts/probe_r11_bucket_retention.py`).
Evaluates V5 checkpoints starting directly from held-out val snapshots in:
  - bucket_a_r5_7_20_val.btdbarch (2-0+ live)
  - bucket_b_r3_4_10_val.btdbarch (1-0 live)
  - bucket_c_r1_2_00_val.btdbarch (0-0 live)
against native Rust DfaReferenceBot (mode=26), reporting WR, Max10+, Max20+, Max30+, SoldF, FarmP1, FarmP2.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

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
)
from scripts.build_fork_archive import load_fork_archive
from scripts.eval_v5_scoreboard import _load_v5_for_eval

TRAIN_MAPS = [
    "data/maps/offside.toml",
    "data/maps/battle_sands.toml",
    "data/maps/water_hazard.toml",
    "data/maps/roadblock.toml",
    "data/maps/concrete_alley.toml",
    "data/maps/lily_pads.toml",
    "data/maps/interchange.toml",
]

VAL_ARCHIVES = {
    "bucket_a_20": "data/fork_archives/r11_farm_ladder/bucket_a_r5_7_20_val.btdbarch",
    "bucket_b_10": "data/fork_archives/r11_farm_ladder/bucket_b_r3_4_10_val.btdbarch",
    "bucket_c_00": "data/fork_archives/r11_farm_ladder/bucket_c_r1_2_00_val.btdbarch",
}


def probe_bucket(
    model: Any,
    meta: Dict[str, Any],
    snaps: List[Any],
    n_games: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    seed: int = 202622,
) -> Dict[str, Any]:
    N = min(int(n_games), len(snaps))
    env = btdb_env.VecOffsideEnv(
        "data", N, 6, 20000, 26, 0.0, False, TRAIN_MAPS, 0, True, False, int(seed)
    )
    if meta.get("disable_reserve", False):
        env.set_disable_reserve(True)
    if meta.get("wait1_only", False):
        env.set_wait1_only(True)
    env.set_fork_archive(snaps, 1.0, True)

    cf, cxy = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
    ok = model.encode_oracle_static_keys(torch.from_numpy(cf).to(device, dtype=amp_dtype))
    cxy_g = torch.from_numpy(cxy).to(device, dtype=torch.float32)
    bm64, bm24, bm16 = _make_bit_masks_64(device), _make_bit_masks_24(device), _make_bit_masks_16(device)
    s2r = build_sim2real_obs_mask(V5_OBS_DIM, device, amp_dtype)

    obs = np.empty((N, V5_OBS_DIM), dtype=np.uint16)
    tm = np.empty((N, V5_NUM_TYPES), dtype=np.bool_)
    pm = np.empty((N, V5_NUM_PTR_TYPES), dtype=np.uint32)
    cand = np.empty((N, 3, 2), dtype=np.uint64)
    rew = np.empty((N,), dtype=np.float32)
    done = np.empty((N,), dtype=np.float32)
    rnd = np.empty((N,), dtype=np.int32)
    win = np.empty((N,), dtype=np.int32)
    aw = np.ones((N,), dtype=np.uint8)
    dtn = np.ones((N,), dtype=np.uint8)
    mids = np.zeros((N,), dtype=np.int64)

    env.reset_v5_into_bf16(obs, tm, pm, place_mode="oracle_ptr", cand_bits_p0=cand, map_ids=mids)
    for i in range(N):
        env.restore_env(i, snaps[i % len(snaps)])
    env.extract_obs_v5_into_bf16(obs, tm, pm, place_mode="oracle_ptr", cand_bits_p0=cand, map_ids=mids)
    h = model.init_hidden(N, device, dtype=amp_dtype)
    fin = np.zeros(N, dtype=bool)

    max_10 = np.zeros(N, dtype=np.int32)
    max_20 = np.zeros(N, dtype=np.int32)
    max_30 = np.zeros(N, dtype=np.int32)
    farm_sells = np.zeros(N, dtype=np.int32)
    farm_p1 = np.zeros(N, dtype=np.int32)
    farm_p2 = np.zeros(N, dtype=np.int32)
    wins = np.zeros(N, dtype=np.float32)
    end_r = np.zeros(N, dtype=np.int32)

    with torch.no_grad():
        for _ in range(3400):
            op = torch.from_numpy(obs).view(torch.bfloat16).to(device, dtype=amp_dtype)
            oa = apply_sim2real_obs_mask(op, s2r)
            op_f = op.float().cpu().numpy()
            tw = op_f[:, 220:508].reshape(N, 24, 12)
            isf = (tw[..., 0] > 0.5) & (tw[..., 2] > 0.5)
            p1 = np.rint(tw[..., 6] * 4.0).astype(np.int32)

            act = ~fin
            np.maximum(max_10, (isf & (p1 >= 1)).sum(axis=1) * act, out=max_10)
            np.maximum(max_20, (isf & (p1 >= 2)).sum(axis=1) * act, out=max_20)
            np.maximum(max_30, (isf & (p1 >= 3)).sum(axis=1) * act, out=max_30)

            out = act_v5_batch(
                model=model, env=env, player_idx=0, env_indices_np=None,
                obs_actor_gpu=oa, obs_priv_gpu=None,
                tmask_gpu=torch.from_numpy(tm).to(device),
                pmask_gpu=torch.from_numpy(pm.view(np.int32)).to(device),
                place_bits_gpu=torch.from_numpy(cand.view(np.int64)).to(device),
                map_ids_gpu=torch.from_numpy(mids).to(device),
                awake_mask_gpu=torch.from_numpy(aw > 0).to(device),
                h=h, hc=None,
                bit_masks_64=bm64, bit_masks_24=bm24, bit_masks_16=bm16,
                oracle_static_keys=ok, oracle_cand_xy=cxy_g, static_map_grid=None,
                greedy=False, compute_logp=False, amp_dtype=amp_dtype,
            )
            h = out["h"]
            at_np = out["at_np"]
            a1_np = out["arg1_np"]

            aw_act = act & (aw > 0)
            for i in np.flatnonzero(aw_act & (at_np == 8)):
                if isf[i, min(23, int(a1_np[i]))]:
                    farm_sells[i] += 1
            for i in np.flatnonzero(aw_act & (at_np == 6)):
                if isf[i, min(23, int(a1_np[i]))]:
                    farm_p1[i] += 1
            for i in np.flatnonzero(aw_act & (at_np == 7)):
                if isf[i, min(23, int(a1_np[i]))]:
                    farm_p2[i] += 1

            env.step_v5_into_bf16(
                at_np, a1_np, out["arg2_np"], None, None, None,
                obs, tm, pm, rew, done, rnd, win, aw, dtn,
                place_mode="oracle_ptr", cand_bits_p0=cand, map_ids=mids,
            )
            jd = (done > 0.5) & (~fin)
            if jd.any():
                wins[jd] = np.where(win[jd] > 0, 1.0, np.where(win[jd] == 0, 0.5, 0.0))
                end_r[jd] = rnd[jd]
                fin |= jd
            if fin.all():
                break

    return {
        "games": N,
        "wr_pct": round(100.0 * float(wins.mean()), 1),
        "avg_r": round(float(end_r.mean()), 2),
        "max_10_plus": round(float(max_10.mean()), 2),
        "max_20_plus": round(float(max_20.mean()), 2),
        "max_30_plus": round(float(max_30.mean()), 2),
        "sold_f": round(float(farm_sells.mean()), 2),
        "farm_p1": round(float(farm_p1.mean()), 2),
        "farm_p2": round(float(farm_p2.mean()), 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--games", type=int, default=64)
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    loaded_snaps = {k: load_fork_archive(p, expected_sim_hash=None)[0] for k, p in VAL_ARCHIVES.items()}

    out_all: Dict[str, Any] = {}
    t0 = time.perf_counter()
    for ck in args.ckpts:
        ck_p = Path(ck)
        label = f"{ck_p.parent.name}/{ck_p.stem}"
        model, meta = _load_v5_for_eval(ck_p, device, amp_dtype, allow_hash_mismatch=True)
        res = {}
        print(f"\n[{label}] (upd={meta.get('update', 0)}):", flush=True)
        for bname, snaps in loaded_snaps.items():
            r = probe_bucket(model, meta, snaps, args.games, device, amp_dtype)
            res[bname] = r
            print(
                f"  {bname:12s}: WR={r['wr_pct']:5.1f}% AvgR={r['avg_r']:4.1f} | "
                f"Max10+={r['max_10_plus']:.2f} Max20+={r['max_20_plus']:.2f} Max30+={r['max_30_plus']:.2f} | "
                f"SoldF={r['sold_f']:.2f} P1={r['farm_p1']:.2f} P2={r['farm_p2']:.2f}",
                flush=True,
            )
        out_all[label] = res
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(out_all, indent=2), encoding="utf-8")
    print(f"\nDone in {time.perf_counter()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
