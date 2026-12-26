"""
Gate 3A — Exact Mirror-Balanced Cross-Architecture H2H Evaluator (`v4 Spatial` vs `V5-min`).

Pits ANY V5 `V5DFAGruPolicy` directly against ANY v4 `SpatialDFAGruPolicy` on the exact same
`VecOffsideEnv` via Rust `step_mixed_v4_v5_into_bf16`, so BOTH policies act in their native
action spaces with ZERO placement snap loss on either side!

Usage:
  .venv/Scripts/python.exe scripts/eval_v4_vs_v5_h2h.py ^
    --v5-ckpt checkpoints_gate3/v5min_clone_s303.pt ^
    --v4-ckpts checkpoints_gate2_m22/s303/spatial_latest.pt checkpoints_gate2_m22/s101/spatial_latest.pt ^
    --games 400 --sim2real --out-md logs/gate3_v5min/h2h_v5_vs_v4.md --out-json logs/gate3_v5min/h2h_v5_vs_v4.json
"""

from __future__ import annotations

import argparse
import datetime as _dt
import inspect
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import btdb_env
from rl.cand_map_summary import build_cand_map_summary
from rl.train_spatial import (
    SPATIAL_NUM_TYPES,
    V4_OBS_DIM,
    act_spatial_batch,
    apply_sim2real_obs_mask as apply_v4_sim2real,
    build_sim2real_obs_mask as build_v4_sim2real_mask,
    load_spatial_model,
)
from rl.train_v5 import (
    NUM_TOWER_SLOTS,
    OWN_TOWERS_END,
    OWN_TOWERS_START,
    SPATIAL_WORDS,
    TOWER_FEAT_DIM,
    V5_NUM_PTR_TYPES,
    V5_NUM_TYPES,
    V5_OBS_DIM,
    v5_obs_to_v4_obs,
    V5_ORACLE_K_DEFAULT,
    _make_bit_masks_16,
    _make_bit_masks_24,
    _make_bit_masks_64,
    act_v5_batch,
    apply_sim2real_obs_mask as apply_v5_sim2real,
    build_sim2real_obs_mask as build_v5_sim2real_mask,
    load_v5_model,
    make_strategy_z_tensor,
)
from scripts.eval_v5_scoreboard import two_proportion_z, wilson_ci


def _call_act_v5_batch_with_map_summaries(
    act_v5_batch_fn: Any,
    map_summaries: Any = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    if "map_summaries" in inspect.signature(act_v5_batch_fn).parameters:
        kwargs["map_summaries"] = map_summaries
    return act_v5_batch_fn(**kwargs)


def _eval_mixed_half(
    v5_model: Any,
    v5_meta: Dict[str, Any],
    v4_model: Any,
    v5_is_p0: bool,
    data_dir: str,
    map_paths: List[str],
    n_games: int,
    batch_size: int,
    frame_skip: int,
    max_ticks: int,
    greedy: bool,
    v5_s2r_mask: Optional[torch.Tensor],
    v4_s2r_mask: Optional[torch.Tensor],
    device: torch.device,
    amp_dtype: torch.dtype,
    seed: int,
) -> Dict[str, Any]:
    if n_games <= 0:
        return {"completed": 0, "v5_wins": 0, "draws": 0, "v4_wins": 0, "rounds": [], "v5_scores": [], "v5_farm_games": 0, "v4_farm_games": 0}

    place_mode = v5_model.spatial_arch
    eff_batch = max(1, min(int(batch_size), int(n_games)))
    env = btdb_env.VecOffsideEnv(
        data_dir, eff_batch, frame_skip, max_ticks, 0, 0.0, False, map_paths, 0, True, False, int(seed) & 0xFFFFFFFFFFFFFFFF
    )
    if v5_meta.get("disable_reserve", False):
        env.set_disable_reserve(True)
    if v5_meta.get("wait1_only", False):
        env.set_wait1_only(True)

    bit_masks_64 = _make_bit_masks_64(device)
    bit_masks_24 = _make_bit_masks_24(device)
    bit_masks_16 = _make_bit_masks_16(device)

    z_role = v5_meta.get("strategy_z", "")
    z_gpu = make_strategy_z_tensor(z_role, eff_batch, int(getattr(v5_model, "z_dim", 0)), device, amp_dtype) if z_role else None

    with torch.no_grad():
        sp_tab = torch.from_numpy(env.map_spatial_table()).to(device, dtype=amp_dtype)
        v4_k_table = v4_model.encode_coarse_table(sp_tab)
        map_summaries_g = None
        if place_mode == "oracle_ptr":
            cf_np, cxy_np = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
            cand_feats_g = torch.from_numpy(cf_np).to(device, dtype=amp_dtype)
            map_summaries_g = build_cand_map_summary(cand_feats_g).to(device=device, dtype=amp_dtype)
            oracle_keys = v5_model.encode_oracle_static_keys(cand_feats_g)
            cand_xy_g = torch.from_numpy(cxy_np).to(device, dtype=torch.float32)
            static_grid = None
        else:
            oracle_keys = cand_xy_g = None
            if int(getattr(v5_model, "map_summary_dim", 0)) > 0:
                cf_np, _ = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
                cand_feats_g = torch.from_numpy(cf_np).to(device, dtype=amp_dtype)
                map_summaries_g = build_cand_map_summary(cand_feats_g).to(device=device, dtype=amp_dtype)
            static_grid = v5_model.build_static_map_grid(sp_tab)

    obs0_np = np.empty((eff_batch, V5_OBS_DIM), dtype=np.uint16)
    tm0_np = np.empty((eff_batch, V5_NUM_TYPES), dtype=np.bool_)
    pm0_np = np.empty((eff_batch, V5_NUM_PTR_TYPES), dtype=np.uint32)
    obs1_np = np.empty((eff_batch, V5_OBS_DIM), dtype=np.uint16)
    tm1_np = np.empty((eff_batch, V5_NUM_TYPES), dtype=np.bool_)
    pm1_np = np.empty((eff_batch, V5_NUM_PTR_TYPES), dtype=np.uint32)

    cand0_np = np.empty((eff_batch, 3, 2), dtype=np.uint64) if place_mode == "oracle_ptr" else None
    cand1_np = np.empty((eff_batch, 3, 2), dtype=np.uint64) if place_mode == "oracle_ptr" else None
    cb0_np = np.empty((eff_batch, 3, SPATIAL_WORDS), dtype=np.uint64) if place_mode == "resunet_micro" else None
    cb1_np = np.empty((eff_batch, 3, SPATIAL_WORDS), dtype=np.uint64) if place_mode == "resunet_micro" else None

    v4_tm_np = np.empty((eff_batch, SPATIAL_NUM_TYPES), dtype=np.bool_)
    rew_np = np.empty((eff_batch,), dtype=np.float32)
    done_np = np.empty((eff_batch,), dtype=np.float32)
    rnd_np = np.empty((eff_batch,), dtype=np.int32)
    win_np = np.empty((eff_batch,), dtype=np.int32)
    aw0_np = np.ones((eff_batch,), dtype=np.uint8)
    aw1_np = np.ones((eff_batch,), dtype=np.uint8)
    mids_np = np.empty((eff_batch,), dtype=np.int64)

    v5_wins = draws = v4_wins = 0
    v5_farm_games = v4_farm_games = 0
    slot_rounds = np.zeros((int(n_games),), dtype=np.int32)
    slot_v5_scores = np.full((int(n_games),), 0.5, dtype=np.float64)
    slot_filled = np.zeros((int(n_games),), dtype=bool)
    max_steps = (max_ticks // max(frame_skip, 1)) + 16
    remaining = int(n_games)
    batch_offset = 0
    v4_pi = 1 if v5_is_p0 else 0
    v5_pi = 0 if v5_is_p0 else 1
    forbid_farm = bool(v5_meta.get("forbid_farm", False))

    with torch.no_grad():
        while remaining > 0:
            take = min(eff_batch, remaining)
            env.reset_v5_into_bf16(
                obs0_np, tm0_np, pm0_np,
                place_mode=place_mode,
                cand_bits_p0=cand0_np,
                coarse_bits_p0=cb0_np,
                obs_p1=obs1_np,
                type_mask_p1=tm1_np,
                ptr_mask_p1=pm1_np,
                cand_bits_p1=cand1_np,
                coarse_bits_p1=cb1_np,
                map_ids=mids_np,
            )
            aw0_np.fill(1)
            aw1_np.fill(1)
            h_v5 = v5_model.init_hidden(eff_batch, device, dtype=amp_dtype)
            h_v4 = v4_model.init_hidden(eff_batch, device, dtype=amp_dtype)

            finished = np.zeros(eff_batch, dtype=bool)
            if take < eff_batch:
                finished[take:] = True
            v5_has_farm = np.zeros(eff_batch, dtype=bool)
            v4_has_farm = np.zeros(eff_batch, dtype=bool)

            for _ in range(max_steps):
                o0_priv = torch.from_numpy(obs0_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
                o1_priv = torch.from_numpy(obs1_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
                mi_g = torch.from_numpy(mids_np).to(device, non_blocking=True)

                o_v5_priv = o0_priv if v5_is_p0 else o1_priv
                o_v4_priv = o1_priv if v5_is_p0 else o0_priv

                # Track farm usage directly from live obs towers
                tw5 = o_v5_priv[:, OWN_TOWERS_START:OWN_TOWERS_END].view(eff_batch, NUM_TOWER_SLOTS, TOWER_FEAT_DIM)
                tw4 = o_v4_priv[:, OWN_TOWERS_START:OWN_TOWERS_END].view(eff_batch, NUM_TOWER_SLOTS, TOWER_FEAT_DIM)
                f5_now = ((tw5[..., 0] > 0.5) & (tw5[..., 2] > 0.5)).any(dim=-1).cpu().numpy()
                f4_now = ((tw4[..., 0] > 0.5) & (tw4[..., 2] > 0.5)).any(dim=-1).cpu().numpy()
                active = ~finished
                v5_has_farm |= active & f5_now
                v4_has_farm |= active & f4_now

                # V5 side inference
                o_v5_act = apply_v5_sim2real(o_v5_priv, v5_s2r_mask)
                tm_v5_g = torch.from_numpy(tm0_np if v5_is_p0 else tm1_np).to(device, non_blocking=True)
                if forbid_farm:
                    tm_v5_g[:, 4] = False
                    tm_v5_g[:, 21] = False
                pm_v5_g = torch.from_numpy((pm0_np if v5_is_p0 else pm1_np).view(np.int32)).to(device, non_blocking=True)
                pb_src = (cand0_np if v5_is_p0 else cand1_np) if place_mode == "oracle_ptr" else (cb0_np if v5_is_p0 else cb1_np)
                pb_v5_g = torch.from_numpy(pb_src.view(np.int64)).to(device, non_blocking=True)
                aw_v5_np = (aw0_np if v5_is_p0 else aw1_np) > 0
                aw_v5_g = torch.from_numpy(aw_v5_np).to(device, non_blocking=True)

                out_v5 = _call_act_v5_batch_with_map_summaries(
                    act_v5_batch,
                    map_summaries=map_summaries_g,
                    model=v5_model,
                    env=env,
                    player_idx=v5_pi,
                    env_indices_np=None,
                    obs_actor_gpu=o_v5_act,
                    obs_priv_gpu=None,
                    tmask_gpu=tm_v5_g,
                    pmask_gpu=pm_v5_g,
                    place_bits_gpu=pb_v5_g,
                    map_ids_gpu=mi_g,
                    awake_mask_gpu=aw_v5_g,
                    awake_mask_cpu=aw_v5_np,
                    h=h_v5,
                    hc=None,
                    bit_masks_64=bit_masks_64,
                    bit_masks_24=bit_masks_24,
                    bit_masks_16=bit_masks_16,
                    oracle_static_keys=oracle_keys,
                    oracle_cand_xy=cand_xy_g,
                    static_map_grid=static_grid,
                    z_gpu=z_gpu,
                    greedy=greedy,
                    compute_logp=False,
                    amp_dtype=amp_dtype,
                )
                h_v5 = out_v5["h"]

                # v4 side inference (native 45x1200x64 spatial action space, ZERO snap loss!)
                o_v4_act = apply_v4_sim2real(v5_obs_to_v4_obs(o_v4_priv), v4_s2r_mask)
                env.get_spatial_type_masks_into(v4_pi, v4_tm_np)
                v4_tm_g = torch.from_numpy(v4_tm_np).to(device, non_blocking=True)
                at4, ac4, af4, _, _, _, _, _, h_v4, _, _ = act_spatial_batch(
                    v4_model, env, v4_pi, None, o_v4_act, v4_tm_g, None, mi_g,
                    v4_k_table, h_v4, bit_masks_64, greedy=greedy, amp_dtype=amp_dtype,
                )

                if v5_is_p0:
                    at0, a10, a20 = out_v5["at_np"], out_v5["arg1_np"], out_v5["arg2_np"]
                    at1, a11, a21 = at4, ac4, af4
                else:
                    at0, a10, a20 = at4, ac4, af4
                    at1, a11, a21 = out_v5["at_np"], out_v5["arg1_np"], out_v5["arg2_np"]

                env.step_mixed_v4_v5_into_bf16(
                    v5_is_p0, (not v5_is_p0),
                    at0, a10, a20,
                    at1, a11, a21,
                    obs0_np, tm0_np, pm0_np,
                    obs1_np, tm1_np, pm1_np,
                    rew_np, done_np, rnd_np, win_np,
                    aw0_np, aw1_np,
                    place_mode=place_mode,
                    cand_bits_p0=cand0_np,
                    cand_bits_p1=cand1_np,
                    coarse_bits_p0=cb0_np,
                    coarse_bits_p1=cb1_np,
                    map_ids=mids_np,
                )

                done_mask = done_np > 0.5
                if done_mask.any():
                    just_done = done_mask & (~finished)
                    if just_done.any():
                        for i in np.flatnonzero(just_done):
                            finished[i] = True
                            g_idx = batch_offset + int(i)
                            slot_rounds[g_idx] = int(rnd_np[i])
                            slot_filled[g_idx] = True
                            wc = int(win_np[i])
                            if v5_has_farm[i]:
                                v5_farm_games += 1
                            if v4_has_farm[i]:
                                v4_farm_games += 1
                            v5_wc = wc if v5_is_p0 else -wc
                            if v5_wc > 0:
                                v5_wins += 1
                                slot_v5_scores[g_idx] = 1.0
                            elif v5_wc < 0:
                                v4_wins += 1
                                slot_v5_scores[g_idx] = 0.0
                            else:
                                draws += 1
                                slot_v5_scores[g_idx] = 0.5
                    d_gpu = torch.from_numpy(done_mask).to(device)
                    h_v5[:, d_gpu, :] = 0.0
                    h_v4[:, d_gpu, :] = 0.0

                if finished.all():
                    break

            batch_offset += take
            remaining -= take

    rounds_list = slot_rounds[slot_filled].tolist()
    v5_scores_list = slot_v5_scores[slot_filled].tolist()
    return {
        "completed": v5_wins + draws + v4_wins,
        "v5_wins": v5_wins,
        "draws": draws,
        "v4_wins": v4_wins,
        "rounds": rounds_list,
        "v5_scores": v5_scores_list,
        "v5_farm_games": v5_farm_games,
        "v4_farm_games": v4_farm_games,
    }


def evaluate_v5_vs_v4_pair(
    v5_model: Any,
    v5_meta: Dict[str, Any],
    v4_model: Any,
    data_dir: str,
    map_paths: List[str],
    n_games: int,
    batch_size: int,
    frame_skip: int,
    max_ticks: int,
    greedy: bool,
    v5_s2r_mask: Optional[torch.Tensor],
    v4_s2r_mask: Optional[torch.Tensor],
    device: torch.device,
    amp_dtype: torch.dtype,
    seed: int = 0,
) -> Dict[str, Any]:
    n_p0 = n_games // 2
    n_p1 = n_games - n_p0
    # Identical base seed across P0 and P1 halves for exact paired-seed mirroring
    s0 = (int(seed) * 1000003 + 17) & 0xFFFFFFFFFFFFFFFF
    s1 = s0
    h0 = _eval_mixed_half(
        v5_model, v5_meta, v4_model, True, data_dir, map_paths, n_p0, batch_size,
        frame_skip, max_ticks, greedy, v5_s2r_mask, v4_s2r_mask, device, amp_dtype, s0,
    )
    h1 = _eval_mixed_half(
        v5_model, v5_meta, v4_model, False, data_dir, map_paths, n_p1, batch_size,
        frame_skip, max_ticks, greedy, v5_s2r_mask, v4_s2r_mask, device, amp_dtype, s1,
    )
    v5_w = h0["v5_wins"] + h1["v5_wins"]
    v4_w = h0["v4_wins"] + h1["v4_wins"]
    dr = h0["draws"] + h1["draws"]
    comp = v5_w + v4_w + dr
    wr, lo, hi = wilson_ci(v5_w + 0.5 * dr, comp)
    e0 = h0["v5_wins"] + 0.5 * h0["draws"]
    e1 = h1["v5_wins"] + 0.5 * h1["draws"]
    wr0, _, _ = wilson_ci(e0, h0["completed"])
    wr1, _, _ = wilson_ci(e1, h1["completed"])

    h0_scores = h0.get("v5_scores") or []
    h1_scores = h1.get("v5_scores") or []
    n_paired = min(len(h0_scores), len(h1_scores))
    if n_paired >= 2:
        pair_scores_arr = 0.5 * (
            np.asarray(h0_scores[:n_paired], dtype=np.float64)
            + np.asarray(h1_scores[:n_paired], dtype=np.float64)
        )
        rng_b = np.random.default_rng((int(seed) ^ 0x5A17) & 0xFFFFFFFF)
        idx_b = rng_b.integers(0, n_paired, size=(5000, n_paired))
        b_means = pair_scores_arr[idx_b].mean(axis=1)
        paired_lo = float(np.percentile(b_means, 2.5))
        paired_hi = float(np.percentile(b_means, 97.5))
        pair_scores_list = [round(float(x), 4) for x in pair_scores_arr.tolist()]
    elif n_paired == 1:
        ps0 = 0.5 * (float(h0_scores[0]) + float(h1_scores[0]))
        pair_scores_list = [round(ps0, 4)]
        paired_lo, paired_hi = lo, hi
    else:
        pair_scores_list = []
        paired_lo, paired_hi = lo, hi

    all_r = h0["rounds"] + h1["rounds"]
    r_arr = np.asarray(all_r, dtype=np.float64) if all_r else np.zeros(1, dtype=np.float64)
    return {
        "completed": int(comp),
        "v5_wins": int(v5_w),
        "draws": int(dr),
        "v4_wins": int(v4_w),
        "v5_wr_pct": round(100.0 * wr, 3),
        "ci_lo_pct": round(100.0 * lo, 3),
        "ci_hi_pct": round(100.0 * hi, 3),
        "paired_ci_lo_pct": round(100.0 * paired_lo, 3),
        "paired_ci_hi_pct": round(100.0 * paired_hi, 3),
        "pair_scores": pair_scores_list,
        "v5_as_p0_wr_pct": round(100.0 * wr0, 2),
        "v5_as_p1_wr_pct": round(100.0 * wr1, 2),
        "seat_skew_pp": round(100.0 * (wr0 - wr1), 2),
        "seat_skew_z": round(two_proportion_z(e0, h0["completed"], e1, h1["completed"]), 3),
        "avg_round": round(float(np.mean(r_arr)) if comp > 0 else 0.0, 2),
        "r18_pct": round(100.0 * float(np.sum(r_arr >= 18.0)) / max(comp, 1), 2) if comp > 0 else 0.0,
        "r20_pct": round(100.0 * float(np.sum(r_arr >= 20.0)) / max(comp, 1), 2) if comp > 0 else 0.0,
        "r25_pct": round(100.0 * float(np.sum(r_arr >= 25.0)) / max(comp, 1), 2) if comp > 0 else 0.0,
        "v5_farm_pct": round(100.0 * (h0["v5_farm_games"] + h1["v5_farm_games"]) / max(comp, 1), 1),
        "v4_farm_pct": round(100.0 * (h0["v4_farm_games"] + h1["v4_farm_games"]) / max(comp, 1), 1),
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Mirror-Balanced Cross-Arch H2H Evaluator: V5 vs v4 Spatial")
    p.add_argument("--v5-ckpt", required=True)
    p.add_argument("--v4-ckpts", nargs="+", required=True)
    p.add_argument("--games", type=int, default=400)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--frame-skip", type=int, default=6)
    p.add_argument("--max-ticks", type=int, default=20000)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--map-path", default="data/maps/offside.toml")
    p.add_argument(
        "--sim2real",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Mask privileged opponent obs (default: True; pass --no-sim2real to disable)",
    )
    p.add_argument("--per-ckpt-v4-sim2real", action="store_true", help="Apply sim2real obs mask to each v4 checkpoint based on its saved `sim2real` metadata")
    p.add_argument("--greedy", action="store_true")
    p.add_argument("--allow-hash-mismatch", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--out-md", default="")
    p.add_argument("--out-json", default="")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    map_paths = [m.strip() for m in args.map_path.split(",") if m.strip()]
    device = torch.device("cuda" if (args.device != "cpu" and torch.cuda.is_available()) else "cpu")
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    sim_hash_val = str(btdb_env.sim_hash(args.data_dir, map_paths))
    if not args.sim2real:
        print(
            "[WARN] --no-sim2real enabled (privileged observations) — results are NOT sim2real-realistic!",
            file=sys.stderr,
            flush=True,
        )

    v5_model, v5_ckpt = load_v5_model(
        args.v5_ckpt, device, expected_sim_hash=sim_hash_val, allow_hash_mismatch=bool(args.allow_hash_mismatch)
    )
    v5_model = v5_model.to(device=device, dtype=amp_dtype).eval()
    if device.type == "cuda":
        v5_model.gru.flatten_parameters()
    v5_meta = {
        "path": args.v5_ckpt,
        "label": Path(args.v5_ckpt).stem,
        "spatial_arch": v5_model.spatial_arch,
        "update": int(v5_ckpt.get("update", -1)),
        "strategy_z": str(v5_ckpt.get("strategy_z", "")),
        "forbid_farm": bool(v5_ckpt.get("forbid_farm", False)),
        "disable_reserve": bool(v5_ckpt.get("disable_reserve", False)),
        "wait1_only": bool(v5_ckpt.get("wait1_only", False)),
    }

    v5_s2r = build_v5_sim2real_mask(V5_OBS_DIM, device, amp_dtype) if args.sim2real else None
    v4_s2r = build_v4_sim2real_mask(V4_OBS_DIM, device, amp_dtype) if args.sim2real else None

    t0 = time.perf_counter()
    results = []
    for idx, v4_path_str in enumerate(args.v4_ckpts):
        v4_p = Path(v4_path_str)
        v4_model, v4_ckpt = load_spatial_model(
            str(v4_p), device, expected_sim_hash=sim_hash_val, allow_hash_mismatch=bool(args.allow_hash_mismatch)
        )
        v4_model = v4_model.to(device=device, dtype=amp_dtype).eval()
        if device.type == "cuda":
            v4_model.gru.flatten_parameters()
        v4_label = f"{v4_p.parent.name}/{v4_p.stem}"
        v4_mask_i = (
            build_v4_sim2real_mask(V4_OBS_DIM, device, amp_dtype)
            if (args.per_ckpt_v4_sim2real and bool(v4_ckpt.get("sim2real", False)))
            else (None if args.per_ckpt_v4_sim2real else v4_s2r)
        )
        res = evaluate_v5_vs_v4_pair(
            v5_model, v5_meta, v4_model, args.data_dir, map_paths,
            int(args.games), int(args.batch_size), int(args.frame_skip), int(args.max_ticks),
            bool(args.greedy), v5_s2r, v4_mask_i, device, amp_dtype, seed=int(args.seed) + idx * 101,
        )
        v4_eff_sim2real = bool(v4_mask_i is not None)
        rec = {
            "v4_label": v4_label,
            "v4_path": str(v4_p),
            "v4_update": int(v4_ckpt.get("update", -1)),
            "v4_ckpt_sim2real": bool(v4_ckpt.get("sim2real", False)),
            "v4_eval_sim2real": v4_eff_sim2real,
            **res,
        }
        results.append(rec)
        print(
            f"[V5 vs v4] {v5_meta['label']} vs {v4_label}: "
            f"{res['v5_wr_pct']:5.1f}% [{res['ci_lo_pct']:4.1f}%, {res['ci_hi_pct']:4.1f}%] "
            f"(P0={res['v5_as_p0_wr_pct']:.1f}%, P1={res['v5_as_p1_wr_pct']:.1f}%, skew={res['seat_skew_pp']:+.1f}pp) "
            f"| AvgR={res['avg_round']:.1f} R18+={res['r18_pct']:.1f}% | Farm V5={res['v5_farm_pct']:.0f}% v4={res['v4_farm_pct']:.0f}%",
            file=sys.stderr,
            flush=True,
        )

    elapsed = time.perf_counter() - t0
    report = {
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_s": round(elapsed, 2),
        "sim_hash": sim_hash_val,
        "v5": v5_meta,
        "games_per_pair": int(args.games),
        "sim2real": bool(args.sim2real),
        "greedy": bool(args.greedy),
        "matches": results,
    }

    lines = [
        f"# Cross-Architecture H2H: `{v5_meta['label']}` (V5 `{v5_meta['spatial_arch']}`) vs `v4 Spatial`",
        "",
        f"- **sim_hash:** `{sim_hash_val}` | **N:** `{args.games}` mirror-balanced games/pair | **sim2real:** `{args.sim2real}` | **Elapsed:** `{elapsed:.1f}s`",
        "",
        "| v4 Opponent | N | V5 WR% [95% Wilson CI] | W-D-L | V5 as P0 | V5 as P1 | Skew | Avg R | R18+% | V5 Farm% | v4 Farm% |",
        "| :--- | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        lines.append(
            f"| `{r['v4_label']}` | {r['completed']} | **{r['v5_wr_pct']:5.1f}%** [{r['ci_lo_pct']:4.1f}%, {r['ci_hi_pct']:4.1f}%] | "
            f"{r['v5_wins']}-{r['draws']}-{r['v4_wins']} | {r['v5_as_p0_wr_pct']:.1f}% | {r['v5_as_p1_wr_pct']:.1f}% | "
            f"{r['seat_skew_pp']:+.1f}pp | {r['avg_round']:.1f} | {r['r18_pct']:.1f}% | {r['v5_farm_pct']:.0f}% | {r['v4_farm_pct']:.0f}% |"
        )
    md = "\n".join(lines) + "\n"
    print(md)

    if args.out_md:
        Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_md).write_text(md, encoding="utf-8")
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
