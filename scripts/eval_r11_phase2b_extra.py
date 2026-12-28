"""
Comprehensive R11 Phase 2b Evaluation Script (`scripts/eval_r11_phase2b_extra.py`):
  1. 400g Mirrored H2H on Offside vs exp_g4_self, v5_psro_g4_s1, v5_psro_g4_s2, v5_randlock_anchor, s1_u700
  2. 400g Held-Out R16-R28 Fork H2H (200 stratified snaps x 2 seats) vs v5_randlock_anchor (V5) & c3_t256_fork25 (V4)
  3. Zero-Leakage 9 Strictly Held-Out Part A4 OOD Maps (50g/map x 2 bots: Grandmaster + ProFarm = 900g)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import btdb_env
from rl.train_spatial import (
    SPATIAL_NUM_TYPES,
    V4_OBS_DIM,
    act_spatial_batch,
    apply_sim2real_obs_mask as apply_v4_s2r,
    build_sim2real_obs_mask as build_v4_s2r,
    load_spatial_model,
)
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
    v5_obs_to_v4_obs,
)
from scripts.eval_r10_reality_check import (
    FORK_EVAL_ARCHIVE,
    _select_stratified_fork_snaps,
)
from scripts.eval_r11_farm_gate import paired_bootstrap_ci
from scripts.eval_v5_scoreboard import (
    _load_v5_for_eval,
    evaluate_v5_h2h_pair,
    evaluate_v5_vs_bot,
)

OOD9_MAPS: List[str] = [
    "data/maps/indoor_pools.toml",
    "data/maps/off_piste.toml",
    "data/maps/zen_garden.toml",
    "data/maps/mountain_pass.toml",
    "data/maps/hydro_dam.toml",
    "data/maps/shipwreck.toml",
    "data/maps/yin_yang.toml",
    "data/maps/battle_river.toml",
    "data/maps/bloon_circles.toml",
]


@torch.no_grad()
def eval_fork_v5_vs_v5(
    m_a: Any,
    meta_a: Dict[str, Any],
    m_b: Any,
    meta_b: Dict[str, Any],
    snaps: List[Any],
    s2r_mask: torch.Tensor,
    device: torch.device,
    amp_dtype: torch.dtype,
    batch_size: int = 100,
    seed_base: int = 213001,
) -> Dict[str, Any]:
    bm64, bm24, bm16 = _make_bit_masks_64(device), _make_bit_masks_24(device), _make_bit_masks_16(device)
    n_snaps = len(snaps)
    a_scores_p0: List[float] = []
    a_scores_p1: List[float] = []
    rounds_all: List[int] = []
    a_w = d_c = b_w = 0
    smfc_total = 0
    gz_total = 0

    for a_is_p0 in (True, False):
        m0, meta0 = (m_a, meta_a) if a_is_p0 else (m_b, meta_b)
        m1, meta1 = (m_b, meta_b) if a_is_p0 else (m_a, meta_a)
        env = btdb_env.VecOffsideEnv(
            "data", min(batch_size, n_snaps), 6, 20000, 0, 0.0, False, ["data/maps/offside.toml"], 0, True, False,
            seed_base + (0 if a_is_p0 else 997),
        )
        if meta0.get("disable_reserve", False) or meta1.get("disable_reserve", False):
            env.set_disable_reserve(True)
        B = min(batch_size, n_snaps)
        cf, cxy = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
        cf_g = torch.from_numpy(cf).to(device, dtype=amp_dtype)
        cxy_g = torch.from_numpy(cxy).to(device, dtype=torch.float32)
        ok0 = m0.encode_oracle_static_keys(cf_g)
        ok1 = m1.encode_oracle_static_keys(cf_g)

        obs0 = np.empty((B, V5_OBS_DIM), dtype=np.uint16)
        tm0 = np.empty((B, V5_NUM_TYPES), dtype=np.bool_)
        pm0 = np.empty((B, V5_NUM_PTR_TYPES), dtype=np.uint32)
        cand0 = np.empty((B, 3, 2), dtype=np.uint64)
        obs1 = np.empty((B, V5_OBS_DIM), dtype=np.uint16)
        tm1 = np.empty((B, V5_NUM_TYPES), dtype=np.bool_)
        pm1 = np.empty((B, V5_NUM_PTR_TYPES), dtype=np.uint32)
        cand1 = np.empty((B, 3, 2), dtype=np.uint64)
        rew = np.empty((B,), dtype=np.float32)
        done = np.empty((B,), dtype=np.float32)
        rnd = np.empty((B,), dtype=np.int32)
        win = np.empty((B,), dtype=np.int32)
        aw0 = np.ones((B,), dtype=np.uint8)
        aw1 = np.ones((B,), dtype=np.uint8)
        dt0 = np.ones((B,), dtype=np.uint8)
        mids = np.zeros((B,), dtype=np.int64)

        has_lk0 = bool(getattr(m0, "has_ep_locked_feature", False))
        has_lk1 = bool(getattr(m1, "has_ep_locked_feature", False))
        zeros_lk = torch.zeros((B, 1), dtype=amp_dtype, device=device)

        idx_cursor = 0
        while idx_cursor < n_snaps:
            take = min(B, n_snaps - idx_cursor)
            env.reset_v5_into_bf16(
                obs0, tm0, pm0, place_mode="oracle_ptr", cand_bits_p0=cand0,
                obs_p1=obs1, type_mask_p1=tm1, ptr_mask_p1=pm1, cand_bits_p1=cand1, map_ids=mids,
            )
            for i in range(take):
                env.restore_env(i, snaps[idx_cursor + i])
            env.extract_obs_v5_into_bf16(
                obs0, tm0, pm0, place_mode="oracle_ptr", cand_bits_p0=cand0,
                obs_p1=obs1, type_mask_p1=tm1, ptr_mask_p1=pm1, cand_bits_p1=cand1, map_ids=mids,
            )
            aw0.fill(1); aw1.fill(1)
            h0 = m0.init_hidden(B, device, dtype=amp_dtype)
            h1 = m1.init_hidden(B, device, dtype=amp_dtype)
            fin = np.zeros(B, dtype=bool)
            if take < B:
                fin[take:] = True
            batch_scores = [0.5] * take

            for _ in range(3400):
                oa0 = apply_sim2real_obs_mask(torch.from_numpy(obs0).view(torch.bfloat16).to(device, dtype=amp_dtype), s2r_mask)
                oa1 = apply_sim2real_obs_mask(torch.from_numpy(obs1).view(torch.bfloat16).to(device, dtype=amp_dtype), s2r_mask)
                if has_lk0:
                    oa0 = torch.cat((oa0, zeros_lk), dim=-1)
                if has_lk1:
                    oa1 = torch.cat((oa1, zeros_lk), dim=-1)
                o0 = act_v5_batch(
                    model=m0, env=env, player_idx=0, env_indices_np=None, obs_actor_gpu=oa0, obs_priv_gpu=None,
                    tmask_gpu=torch.from_numpy(tm0).to(device), pmask_gpu=torch.from_numpy(pm0.view(np.int32)).to(device),
                    place_bits_gpu=torch.from_numpy(cand0.view(np.int64)).to(device), map_ids_gpu=torch.from_numpy(mids).to(device),
                    awake_mask_gpu=torch.from_numpy(aw0 > 0).to(device), h=h0, hc=None,
                    bit_masks_64=bm64, bit_masks_24=bm24, bit_masks_16=bm16,
                    oracle_static_keys=ok0, oracle_cand_xy=cxy_g, static_map_grid=None,
                    greedy=False, compute_logp=False, amp_dtype=amp_dtype,
                )
                o1 = act_v5_batch(
                    model=m1, env=env, player_idx=1, env_indices_np=None, obs_actor_gpu=oa1, obs_priv_gpu=None,
                    tmask_gpu=torch.from_numpy(tm1).to(device), pmask_gpu=torch.from_numpy(pm1.view(np.int32)).to(device),
                    place_bits_gpu=torch.from_numpy(cand1.view(np.int64)).to(device), map_ids_gpu=torch.from_numpy(mids).to(device),
                    awake_mask_gpu=torch.from_numpy(aw1 > 0).to(device), h=h1, hc=None,
                    bit_masks_64=bm64, bit_masks_24=bm24, bit_masks_16=bm16,
                    oracle_static_keys=ok1, oracle_cand_xy=cxy_g, static_map_grid=None,
                    greedy=False, compute_logp=False, amp_dtype=amp_dtype,
                )
                h0, h1 = o0["h"], o1["h"]
                # Track SMFC / GZ Ability activations for model A
                at_a = o0["at_np"] if a_is_p0 else o1["at_np"]
                a1_a = o0["arg1_np"] if a_is_p0 else o1["arg1_np"]
                aw_a = aw0 if a_is_p0 else aw1
                obs_a_u16 = obs0 if a_is_p0 else obs1
                ab_mask = (~fin) & (aw_a > 0) & (at_a == 16)
                if ab_mask.any():
                    tw_a = (obs_a_u16[:, 220:508].astype(np.uint32) << 16).view(np.float32).reshape(B, 24, 12)
                    for i in np.flatnonzero(ab_mask):
                        sl = int(a1_a[i])
                        if 0 <= sl < 24:
                            if tw_a[i, sl, 1] > 0.5:
                                smfc_total += 1
                            elif tw_a[i, sl, 3] > 0.5:
                                gz_total += 1
                env.step_v5_into_bf16(
                    o0["at_np"], o0["arg1_np"], o0["arg2_np"],
                    o1["at_np"], o1["arg1_np"], o1["arg2_np"],
                    obs0, tm0, pm0, rew, done, rnd, win, aw0, dt0,
                    place_mode="oracle_ptr", cand_bits_p0=cand0,
                    obs_p1=obs1, type_mask_p1=tm1, ptr_mask_p1=pm1, cand_bits_p1=cand1,
                    awake_p1=aw1, map_ids=mids,
                )
                jd = (done > 0.5) & (~fin)
                if jd.any():
                    for i in np.flatnonzero(jd):
                        fin[i] = True
                        rounds_all.append(int(rnd[i]))
                        wc = int(win[i])
                        a_won = (wc > 0) if a_is_p0 else (wc < 0)
                        b_won = (wc < 0) if a_is_p0 else (wc > 0)
                        if a_won:
                            a_w += 1; batch_scores[i] = 1.0
                        elif b_won:
                            b_w += 1; batch_scores[i] = 0.0
                        else:
                            d_c += 1; batch_scores[i] = 0.5
                if fin.all():
                    break
            if a_is_p0:
                a_scores_p0.extend(batch_scores)
            else:
                a_scores_p1.extend(batch_scores)
            idx_cursor += take

    tot = a_w + d_c + b_w
    sc = (a_w + 0.5 * d_c) / max(tot, 1)
    ci_lo, ci_hi = paired_bootstrap_ci(a_scores_p0, a_scores_p1, seed=seed_base + 11)
    return {
        "games": tot,
        "wdl": f"{a_w}-{d_c}-{b_w}",
        "score_pct": round(100.0 * sc, 2),
        "ci95": [round(100.0 * ci_lo, 2), round(100.0 * ci_hi, 2)],
        "avg_round": round(float(np.mean(rounds_all)), 2),
        "smfc_per_g": round(smfc_total / max(tot, 1), 2),
        "gz_per_g": round(gz_total / max(tot, 1), 2),
    }


@torch.no_grad()
def eval_fork_v5_vs_v4(
    v5_model: Any,
    v5_meta: Dict[str, Any],
    v4_ckpt_path: Path,
    snaps: List[Any],
    v5_s2r_mask: torch.Tensor,
    device: torch.device,
    amp_dtype: torch.dtype,
    batch_size: int = 100,
    seed_base: int = 214001,
) -> Dict[str, Any]:
    v4_model, v4_ck = load_spatial_model(str(v4_ckpt_path), device=device, allow_hash_mismatch=True)
    v4_model = v4_model.to(device=device, dtype=amp_dtype).eval()
    v4_s2r = build_v4_s2r(V4_OBS_DIM, device, amp_dtype) if bool(v4_ck.get("sim2real", True)) else None

    bm64, bm24, bm16 = _make_bit_masks_64(device), _make_bit_masks_24(device), _make_bit_masks_16(device)
    n_snaps = len(snaps)
    a_scores_p0: List[float] = []
    a_scores_p1: List[float] = []
    rounds_all: List[int] = []
    v5_w = d_c = v4_w = 0
    smfc_total = 0
    gz_total = 0

    for v5_is_p0 in (True, False):
        B = min(batch_size, n_snaps)
        env = btdb_env.VecOffsideEnv(
            "data", B, 6, 20000, 0, 0.0, False, ["data/maps/offside.toml"], 0, True, False,
            seed_base + (0 if v5_is_p0 else 997),
        )
        if v5_meta.get("disable_reserve", False):
            env.set_disable_reserve(True)
        sp_tab = torch.from_numpy(env.map_spatial_table()).to(device, dtype=amp_dtype)
        v4_k_table = v4_model.encode_coarse_table(sp_tab)
        cf, cxy = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
        ok_v5 = v5_model.encode_oracle_static_keys(torch.from_numpy(cf).to(device, dtype=amp_dtype))
        cxy_g = torch.from_numpy(cxy).to(device, dtype=torch.float32)

        obs0 = np.empty((B, V5_OBS_DIM), dtype=np.uint16)
        tm0 = np.empty((B, V5_NUM_TYPES), dtype=np.bool_)
        pm0 = np.empty((B, V5_NUM_PTR_TYPES), dtype=np.uint32)
        cand0 = np.empty((B, 3, 2), dtype=np.uint64)
        obs1 = np.empty((B, V5_OBS_DIM), dtype=np.uint16)
        tm1 = np.empty((B, V5_NUM_TYPES), dtype=np.bool_)
        pm1 = np.empty((B, V5_NUM_PTR_TYPES), dtype=np.uint32)
        cand1 = np.empty((B, 3, 2), dtype=np.uint64)
        v4_tm = np.empty((B, SPATIAL_NUM_TYPES), dtype=np.bool_)
        v4_cb = np.empty((B, 3, int(btdb_env.SPATIAL_WORDS)), dtype=np.uint64)
        rew = np.empty((B,), dtype=np.float32)
        done = np.empty((B,), dtype=np.float32)
        rnd = np.empty((B,), dtype=np.int32)
        win = np.empty((B,), dtype=np.int32)
        aw0 = np.ones((B,), dtype=np.uint8)
        aw1 = np.ones((B,), dtype=np.uint8)
        mids = np.zeros((B,), dtype=np.int64)
        v4_pi = 1 if v5_is_p0 else 0
        v5_pi = 0 if v5_is_p0 else 1

        idx_cursor = 0
        while idx_cursor < n_snaps:
            take = min(B, n_snaps - idx_cursor)
            env.reset_v5_into_bf16(
                obs0, tm0, pm0, place_mode="oracle_ptr", cand_bits_p0=cand0,
                obs_p1=obs1, type_mask_p1=tm1, ptr_mask_p1=pm1, cand_bits_p1=cand1, map_ids=mids,
            )
            for i in range(take):
                env.restore_env(i, snaps[idx_cursor + i])
            env.extract_obs_v5_into_bf16(
                obs0, tm0, pm0, place_mode="oracle_ptr", cand_bits_p0=cand0,
                obs_p1=obs1, type_mask_p1=tm1, ptr_mask_p1=pm1, cand_bits_p1=cand1, map_ids=mids,
            )
            aw0.fill(1); aw1.fill(1)
            h_v5 = v5_model.init_hidden(B, device, dtype=amp_dtype)
            h_v4 = v4_model.init_hidden(B, device, dtype=amp_dtype)
            fin = np.zeros(B, dtype=bool)
            if take < B:
                fin[take:] = True
            batch_scores = [0.5] * take

            for _ in range(3400):
                # V5 action
                obs_v5 = obs0 if v5_is_p0 else obs1
                tm_v5 = tm0 if v5_is_p0 else tm1
                pm_v5 = pm0 if v5_is_p0 else pm1
                cand_v5 = cand0 if v5_is_p0 else cand1
                aw_v5 = aw0 if v5_is_p0 else aw1
                oa_v5 = apply_sim2real_obs_mask(torch.from_numpy(obs_v5).view(torch.bfloat16).to(device, dtype=amp_dtype), v5_s2r_mask)
                o5 = act_v5_batch(
                    model=v5_model, env=env, player_idx=v5_pi, env_indices_np=None,
                    obs_actor_gpu=oa_v5, obs_priv_gpu=None,
                    tmask_gpu=torch.from_numpy(tm_v5).to(device),
                    pmask_gpu=torch.from_numpy(pm_v5.view(np.int32)).to(device),
                    place_bits_gpu=torch.from_numpy(cand_v5.view(np.int64)).to(device),
                    map_ids_gpu=torch.from_numpy(mids).to(device),
                    awake_mask_gpu=torch.from_numpy(aw_v5 > 0).to(device),
                    h=h_v5, hc=None, bit_masks_64=bm64, bit_masks_24=bm24, bit_masks_16=bm16,
                    oracle_static_keys=ok_v5, oracle_cand_xy=cxy_g, static_map_grid=None,
                    greedy=False, compute_logp=False, amp_dtype=amp_dtype,
                )
                h_v5 = o5["h"]

                # V4 action (exact match to eval_v4_vs_v5_h2h.py)
                obs_v4_full = obs1 if v5_is_p0 else obs0
                o_v4_priv = torch.from_numpy(obs_v4_full).view(torch.bfloat16).to(device, dtype=amp_dtype)
                o_v4_v4 = v5_obs_to_v4_obs(o_v4_priv)
                oa_v4 = apply_v4_s2r(o_v4_v4, v4_s2r) if v4_s2r is not None else o_v4_v4
                env.get_spatial_type_masks_into(v4_pi, v4_tm)
                at4, ac4, af4, _, _, _, _, _, h_v4, _, _ = act_spatial_batch(
                    v4_model, env, v4_pi, None, oa_v4, torch.from_numpy(v4_tm).to(device), None,
                    torch.from_numpy(mids).to(device), v4_k_table, h_v4, bm64,
                    greedy=False, amp_dtype=amp_dtype,
                )
                if v5_is_p0:
                    at0, a10, a20 = o5["at_np"], o5["arg1_np"], o5["arg2_np"]
                    at1, a11, a21 = at4, ac4, af4
                else:
                    at0, a10, a20 = at4, ac4, af4
                    at1, a11, a21 = o5["at_np"], o5["arg1_np"], o5["arg2_np"]

                aw_v5 = aw0 if v5_is_p0 else aw1
                obs_v5_u16 = obs0 if v5_is_p0 else obs1
                ab_mask = (~fin) & (aw_v5 > 0) & (o5["at_np"] == 16)
                if ab_mask.any():
                    tw_5 = (obs_v5_u16[:, 220:508].astype(np.uint32) << 16).view(np.float32).reshape(B, 24, 12)
                    for i in np.flatnonzero(ab_mask):
                        sl = int(o5["arg1_np"][i])
                        if 0 <= sl < 24:
                            if tw_5[i, sl, 1] > 0.5:
                                smfc_total += 1
                            elif tw_5[i, sl, 3] > 0.5:
                                gz_total += 1

                env.step_mixed_v4_v5_into_bf16(
                    v5_is_p0, (not v5_is_p0),
                    at0, a10, a20,
                    at1, a11, a21,
                    obs0, tm0, pm0, obs1, tm1, pm1,
                    rew, done, rnd, win, aw0, aw1,
                    place_mode="oracle_ptr", cand_bits_p0=cand0, cand_bits_p1=cand1, map_ids=mids,
                )
                jd = (done > 0.5) & (~fin)
                if jd.any():
                    for i in np.flatnonzero(jd):
                        fin[i] = True
                        rounds_all.append(int(rnd[i]))
                        wc = int(win[i])
                        v5_won = (wc > 0) if v5_is_p0 else (wc < 0)
                        v4_won = (wc < 0) if v5_is_p0 else (wc > 0)
                        if v5_won:
                            v5_w += 1; batch_scores[i] = 1.0
                        elif v4_won:
                            v4_w += 1; batch_scores[i] = 0.0
                        else:
                            d_c += 1; batch_scores[i] = 0.5
                if fin.all():
                    break
            if v5_is_p0:
                a_scores_p0.extend(batch_scores)
            else:
                a_scores_p1.extend(batch_scores)
            idx_cursor += take

    tot = v5_w + d_c + v4_w
    sc = (v5_w + 0.5 * d_c) / max(tot, 1)
    ci_lo, ci_hi = paired_bootstrap_ci(a_scores_p0, a_scores_p1, seed=seed_base + 11)
    return {
        "games": tot,
        "wdl": f"{v5_w}-{d_c}-{v4_w}",
        "score_pct": round(100.0 * sc, 2),
        "ci95": [round(100.0 * ci_lo, 2), round(100.0 * ci_hi, 2)],
        "avg_round": round(float(np.mean(rounds_all)), 2),
        "smfc_per_g": round(smfc_total / max(tot, 1), 2),
        "gz_per_g": round(gz_total / max(tot, 1), 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints_r11_farm/v5_macro_farm_v2_s1/ckpt_u700.pt")
    ap.add_argument("--out-json", default="logs/r11_farm/r11_phase2b_extra_eval.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda")
    amp_dtype = torch.bfloat16
    s2r_mask = build_sim2real_obs_mask(V5_OBS_DIM, device, amp_dtype)

    ck_p = Path(args.ckpt)
    m_a, meta_a = _load_v5_for_eval(ck_p, device, amp_dtype, allow_hash_mismatch=True)
    dr_a = bool(meta_a.get("disable_reserve", False))
    w1_a = bool(meta_a.get("wait1_only", False))

    report: Dict[str, Any] = {"ckpt": str(ck_p), "h2h_400g": {}, "forks_r16_28": {}, "ood9": {}}

    print("=== 1. 400g Mirrored Offside H2H vs Gen 4 Champions & s1_u700 ===", flush=True)
    opps = {
        "exp_g4_self": Path("checkpoints_r11_farm/sparring_pool/exp_g4_self.pt"),
        "v5_psro_g4_s1": Path("checkpoints_r11_farm/sparring_pool/v5_psro_g4_s1.pt"),
        "v5_psro_g4_s2": Path("checkpoints_r11_farm/sparring_pool/v5_psro_g4_s2.pt"),
        "v5_randlock_anchor": Path("checkpoints_r11_farm/sparring_pool/v5_randlock_anchor.pt"),
        "s1_u700": Path("checkpoints_r11_farm/sparring_pool/s1_u700.pt"),
        "v2_s1_u700": Path("checkpoints_r11_farm/sparring_pool/v2_s1_u700.pt"),
    }
    loaded_opps = {}
    for oname, opath in opps.items():
        m_b, meta_b = _load_v5_for_eval(opath, device, amp_dtype, allow_hash_mismatch=True)
        loaded_opps[oname] = (m_b, meta_b)
        res = evaluate_v5_h2h_pair(
            model_a=m_a, model_b=m_b,
            data_dir="data", map_paths=["data/maps/offside.toml"],
            n_games=400, batch_size=200, frame_skip=6, max_ticks=20000,
            greedy=False, sim2real_mask=s2r_mask, device=device, amp_dtype=amp_dtype,
            disable_reserve_a=dr_a, disable_reserve_b=bool(meta_b.get("disable_reserve", False)),
            wait1_only_a=w1_a, wait1_only_b=bool(meta_b.get("wait1_only", False)),
            seed=71000,
        )
        aw = res.get("wins_a", res.get("a_wins", 0))
        drw = res.get("draws", 0)
        bw = res.get("wins_b", res.get("b_wins", 0))
        sc = (aw + 0.5 * drw) / max(aw + drw + bw, 1)
        report["h2h_400g"][oname] = {
            "score_pct": round(100.0 * sc, 2),
            "wdl": f"{aw}-{drw}-{bw}",
            "avg_round": round(float(res.get("avg_round", 0.0)), 2),
        }
        print(f"  vs {oname:20s}: {100*sc:6.2f}% ({aw}-{drw}-{bw}, AvgR={res.get('avg_round',0.0):.1f})", flush=True)

    print("\n=== 2. 400g Held-Out R16-R28 Forks (200 snaps x 2 seats) ===", flush=True)
    snaps, _ = _select_stratified_fork_snaps(FORK_EVAL_ARCHIVE, n_snaps=200)
    m_rl, meta_rl = loaded_opps["v5_randlock_anchor"]
    r_fk_v5 = eval_fork_v5_vs_v5(m_a, meta_a, m_rl, meta_rl, snaps, s2r_mask, device, amp_dtype)
    report["forks_r16_28"]["v5_randlock_anchor"] = r_fk_v5
    print(f"  vs v5_randlock_anchor : {r_fk_v5['score_pct']:6.2f}% {r_fk_v5['ci95']} ({r_fk_v5['wdl']}, AvgR={r_fk_v5['avg_round']}, SMFC={r_fk_v5['smfc_per_g']}/g, GZ={r_fk_v5['gz_per_g']}/g)", flush=True)

    r_fk_v4 = eval_fork_v5_vs_v4(
        m_a, meta_a, Path("checkpoints_phase2_c3/c3_t256_fork25/spatial_latest.pt"),
        snaps, s2r_mask, device, amp_dtype,
    )
    report["forks_r16_28"]["c3_t256_fork25"] = r_fk_v4
    print(f"  vs c3_t256_fork25 (V4): {r_fk_v4['score_pct']:6.2f}% {r_fk_v4['ci95']} ({r_fk_v4['wdl']}, AvgR={r_fk_v4['avg_round']}, SMFC={r_fk_v4['smfc_per_g']}/g, GZ={r_fk_v4['gz_per_g']}/g)", flush=True)

    print("\n=== 3. Zero-Leakage 9 Strictly Held-Out Part A4 OOD Maps (900g) ===", flush=True)
    per_map = {}
    gm_w = gm_d = gm_l = pf_w = pf_d = pf_l = 0
    for m_idx, mp in enumerate(OOD9_MAPS):
        slug = Path(mp).stem
        r_gm = evaluate_v5_vs_bot(
            model=m_a, data_dir="data", map_paths=[mp], bot_mode=21,
            n_games=50, batch_size=50, frame_skip=6, max_ticks=20000,
            greedy=False, sim2real_mask=s2r_mask, device=device, amp_dtype=amp_dtype,
            disable_reserve=dr_a, wait1_only=w1_a, seed=51000 + m_idx * 17,
        )
        r_pf = evaluate_v5_vs_bot(
            model=m_a, data_dir="data", map_paths=[mp], bot_mode=5,
            n_games=50, batch_size=50, frame_skip=6, max_ticks=20000,
            greedy=False, sim2real_mask=s2r_mask, device=device, amp_dtype=amp_dtype,
            disable_reserve=dr_a, wait1_only=w1_a, seed=52000 + m_idx * 17,
        )
        gm_w += r_gm["wins"]; gm_d += r_gm["draws"]; gm_l += r_gm["losses"]
        pf_w += r_pf["wins"]; pf_d += r_pf["draws"]; pf_l += r_pf["losses"]
        gm_s = (r_gm["wins"] + 0.5 * r_gm["draws"]) / 50.0
        pf_s = (r_pf["wins"] + 0.5 * r_pf["draws"]) / 50.0
        per_map[slug] = {
            "gm_score": round(100.0 * gm_s, 1), "gm_wdl": f"{r_gm['wins']}-{r_gm['draws']}-{r_gm['losses']}", "gm_avg_r": r_gm["avg_round"],
            "pf_score": round(100.0 * pf_s, 1), "pf_wdl": f"{r_pf['wins']}-{r_pf['draws']}-{r_pf['losses']}", "pf_avg_r": r_pf["avg_round"],
        }
        print(f"  {slug:14s}: GM={100*gm_s:5.1f}% ({per_map[slug]['gm_wdl']}, R{r_gm['avg_round']:4.1f}) | PF={100*pf_s:5.1f}% ({per_map[slug]['pf_wdl']}, R{r_pf['avg_round']:4.1f})", flush=True)
    gm_sc = (gm_w + 0.5 * gm_d) / 450.0
    pf_sc = (pf_w + 0.5 * pf_d) / 450.0
    comb_sc = (gm_w + pf_w + 0.5 * (gm_d + pf_d)) / 900.0
    report["ood9"] = {
        "gm_pooled_pct": round(100.0 * gm_sc, 2), "gm_wdl": f"{gm_w}-{gm_d}-{gm_l}",
        "pf_pooled_pct": round(100.0 * pf_sc, 2), "pf_wdl": f"{pf_w}-{pf_d}-{pf_l}",
        "combined_ood9_pct": round(100.0 * comb_sc, 2), "combined_wdl": f"{gm_w+pf_w}-{gm_d+pf_d}-{gm_l+pf_l}",
        "per_map": per_map,
    }
    print(f"  >> POOLED OOD9: GM={100*gm_sc:.2f}% | PF={100*pf_sc:.2f}% | COMBINED={100*comb_sc:.2f}%", flush=True)

    report["elapsed_s"] = round(time.perf_counter() - t0, 2)
    Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved -> {args.out_json} ({report['elapsed_s']:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
