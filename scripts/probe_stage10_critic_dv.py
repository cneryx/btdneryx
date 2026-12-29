"""
Stage-10.0 Gate #3 (Step-0 Prior-Bias Audit) & Gate #4 (100u Unrestricted Warmup + Counterfactual
Critic dV Probe on 400 Real A_pre20_only States + 20g Live Rollout Farm Upgrade Breakdown).

Usage:
  .venv/Scripts/python.exe scripts/probe_stage10_critic_dv.py
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import btdb_env
from rl.cand_map_summary import build_cand_map_summary
from rl.decoupled_tower_encoder import load_decoupled_from_flat_strict_compat
from rl.train_v5 import (
    NUM_TOWER_SLOTS,
    OWN_TOWERS_START,
    TOWER_FEAT_DIM,
    V5_EXTRA_ECON_START,
    V5_NUM_PTR_TYPES,
    V5_NUM_TYPES,
    V5_OBS_DIM,
    V5_ORACLE_K_DEFAULT,
    V5_PTR_TYPE_START,
    V5DFAGruPolicy,
    _make_bit_masks_24,
    _make_bit_masks_64,
    act_v5_batch,
    apply_sim2real_obs_mask,
    build_sim2real_obs_mask,
    load_v5_model,
    parse_args as parse_train_args,
    run_v5_training,
    save_v5_checkpoint,
)
from scripts.build_fork_archive import load_fork_archive
from scripts.eval_offside_farm_suite import (
    BOT_MODE_DFA_REF,
    BOT_MODE_R13_PUNISHER,
    GameTelemetryStore,
    eval_vs_bot,
    load_v5_policy,
    summarize_telemetry,
)

EXPECTED_SIM_HASH = "1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7"
DEFAULT_SRC_CKPT = "checkpoints_offside_farm_s8/farm_s8_flagship/ckpt_u750.pt"
DEFAULT_LEAGUE_DIR = "checkpoints_offside_farm_s8/league_core_20"
DEFAULT_LATEGAME_ARCHIVE = "data/fork_archives/offside_v2026_5_r18_28_brf_gz_eval.btdbarch"
OFFSIDE_MAP = "data/maps/offside.toml"

ACT_UPGRADE_P1 = 6
ACT_UPGRADE_P2 = 7
ACT_COLLECT_BANK = 17
VERB_UPG_P1 = ACT_UPGRADE_P1 - V5_PTR_TYPE_START      # 0
VERB_UPG_P2 = ACT_UPGRADE_P2 - V5_PTR_TYPE_START      # 1
VERB_COLLECT_BANK = ACT_COLLECT_BANK - V5_PTR_TYPE_START  # 11


def _bootstrap_mean_ci(vals: np.ndarray, n_boot: int = 5000, seed: int = 10101) -> Dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64).reshape(-1)
    n = int(arr.size)
    if n == 0:
        return {"n": 0, "mean": 0.0, "ci95": [0.0, 0.0], "pct_pos": 0.0, "median": 0.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(int(n_boot), n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "n": n,
        "mean": round(float(arr.mean()), 6),
        "median": round(float(np.median(arr)), 6),
        "ci95": [round(float(lo), 6), round(float(hi), 6)],
        "pct_pos": round(100.0 * float((arr > 0.0).mean()), 2),
    }


def _set_cash_in_obs(obs: np.ndarray, cash: float) -> None:
    obs[7] = float(math.log(max(cash, 0.0) + 1.0) / 12.0)


def _get_cash_from_obs(obs: np.ndarray) -> float:
    return float(max(0.0, math.exp(float(obs[7]) * 12.0) - 1.0))


def _farm_inc_for_tier(p1: int, p2: int) -> float:
    if p2 >= 4:
        return (1500.0, 1560.0, 1770.0)[min(p1, 2)]
    if p2 == 3:
        return (675.0, 735.0, 945.0)[min(p1, 2)]
    base = (120.0, 180.0, 420.0, 900.0, 3600.0)[min(p1, 4)]
    return base * (1.50 if p2 >= 2 else 1.0)


def _farm_invested_for_tier(p1: int, p2: int) -> float:
    p1_c = (0.0, 400.0, 1900.0, 5100.0, 17600.0)[min(p1, 4)]
    p2_c = (0.0, 250.0, 3750.0, 6550.0, 12250.0)[min(p2, 4)]
    return 1100.0 + p1_c + p2_c


def _recompute_own_farm_econ_tail(obs: np.ndarray) -> None:
    """Recompute exact obs[1100] (own_farm_sell_liquidity / 10000) & obs[1101] (own_farm_income_per_round / 5000)."""
    tw = obs[OWN_TOWERS_START : OWN_TOWERS_START + NUM_TOWER_SLOTS * TOWER_FEAT_DIM].reshape(
        NUM_TOWER_SLOTS, TOWER_FEAT_DIM
    )
    tot_liq = 0.0
    tot_inc = 0.0
    for s in range(NUM_TOWER_SLOTS):
        if tw[s, 0] > 0.5 and tw[s, 2] > 0.5:
            p1 = int(round(float(tw[s, 6]) * 4.0))
            p2 = int(round(float(tw[s, 7]) * 4.0))
            liq = 0.80 * _farm_invested_for_tier(p1, p2)
            if p2 == 3:
                liq += float(np.clip(tw[s, 10], 0.0, 1.0)) * 5000.0
            elif p2 >= 4:
                liq += float(np.clip(tw[s, 10], 0.0, 1.0)) * 20000.0
            tot_liq += liq
            tot_inc += _farm_inc_for_tier(p1, p2)
    obs[V5_EXTRA_ECON_START + 6] = float(np.clip(tot_liq / 10000.0, 0.0, 20.0))
    obs[V5_EXTRA_ECON_START + 7] = float(np.clip(tot_inc / 5000.0, 0.0, 10.0))


@torch.no_grad()
def harvest_real_offside_states(
    rollout_model: V5DFAGruPolicy,
    critic_models: Dict[str, V5DFAGruPolicy],
    *,
    target_n: int = 400,
    device: torch.device,
    seed: int = 202610,
) -> Dict[str, Any]:
    """
    Runs authentic Offside games (`rollout_model` vs DfaRef mode=26 & R13Punisher mode=32)
    while stepping EVERY critic model's hidden state `hc` synchronously from R1.

    Harvests `target_n` real `A_pre20_only` states (own board has >=1 0-0 or 1-0 Banana Farm
    and zero 2-0+ Plantations, R1..R12, cash >= $250) plus synced `h_actor` and `hc[name]`.
    """
    B = 64
    env = btdb_env.VecOffsideEnv(
        "data", B, 6, 12000, BOT_MODE_DFA_REF, 0.0, False, [OFFSIDE_MAP], 0, True, False, seed
    )
    env.set_disable_reserve(True)
    env.set_wait1_only(True)
    if hasattr(env, "set_forbid_subbrf_farm_p2"):
        env.set_forbid_subbrf_farm_p2(False)

    cf_np, cxy_np = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
    cf_g = torch.from_numpy(cf_np).to(device=device, dtype=torch.float32)
    cxy_g = torch.from_numpy(cxy_np).to(device=device, dtype=torch.float32)
    ms_g = build_cand_map_summary(cf_g).to(device=device, dtype=torch.float32)
    ok_g = rollout_model.encode_oracle_static_keys(cf_g)
    bm64 = _make_bit_masks_64(device)
    bm24 = _make_bit_masks_24(device)
    s2r_mask = build_sim2real_obs_mask(V5_OBS_DIM, device, torch.float32)

    obs_u16 = np.empty((B, V5_OBS_DIM), dtype=np.uint16)
    tm_np = np.empty((B, V5_NUM_TYPES), dtype=np.bool_)
    pm_np = np.empty((B, V5_NUM_PTR_TYPES), dtype=np.uint32)
    pb_np = np.empty((B, 3, 2), dtype=np.uint64)
    mi_np = np.zeros((B,), dtype=np.int64)
    rew_np = np.empty((B,), dtype=np.float32)
    done_np = np.empty((B,), dtype=np.float32)
    rnd_np = np.empty((B,), dtype=np.int32)
    win_np = np.empty((B,), dtype=np.int32)
    aw_np = np.ones((B,), dtype=np.uint8)
    dt_np = np.ones((B,), dtype=np.uint8)
    z_a2 = np.zeros((B,), dtype=np.int64)

    env.reset_v5_into_bf16(
        obs_u16, tm_np, pm_np, place_mode="oracle_ptr", cand_bits_p0=pb_np, map_ids=mi_np
    )
    h_act = rollout_model.init_hidden(B, device, dtype=torch.float32)
    hcs = {k: m.init_critic_hidden(B, device, dtype=torch.float32) for k, m in critic_models.items()}

    out_obs: List[np.ndarray] = []
    out_tm: List[np.ndarray] = []
    out_pm: List[np.ndarray] = []
    out_farm_slot: List[int] = []
    out_dart_slot: List[int] = []
    out_h_act: List[torch.Tensor] = []
    out_hcs: Dict[str, List[torch.Tensor]] = {k: [] for k in critic_models}
    last_cap_step = np.full((B,), -999, dtype=np.int32)

    for step_i in range(2500):
        if len(out_obs) >= target_n:
            break
        obs_f32 = (obs_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
        obs_g = torch.from_numpy(obs_f32).to(device=device, dtype=torch.float32)
        obs_act_g = apply_sim2real_obs_mask(obs_g, s2r_mask)
        mi_g = torch.from_numpy(mi_np).to(device=device)
        ms_step = ms_g.index_select(0, mi_g)

        # Check A_pre20_only eligibility BEFORE stepping hidden states!
        tw_all = obs_f32[:, OWN_TOWERS_START : OWN_TOWERS_START + NUM_TOWER_SLOTS * TOWER_FEAT_DIM].reshape(
            B, NUM_TOWER_SLOTS, TOWER_FEAT_DIM
        )
        for i in range(B):
            if len(out_obs) >= target_n:
                break
            if step_i - int(last_cap_step[i]) < 8:
                continue
            rnd_i = int(round(float(obs_f32[i, 0]) * 40.0))
            if rnd_i < 2 or rnd_i > 12:
                continue
            cash_i = _get_cash_from_obs(obs_f32[i])
            if cash_i < 250.0:
                continue
            tw_i = tw_all[i]
            pres = tw_i[:, 0] > 0.5
            is_farm = pres & (tw_i[:, 2] > 0.5)
            is_dart = pres & (tw_i[:, 1] > 0.5)
            if not is_farm.any():
                continue
            p1_i = np.rint(tw_i[:, 6] * 4.0).astype(np.int32)
            p2_i = np.rint(tw_i[:, 7] * 4.0).astype(np.int32)
            # A_pre20_only: NO 2-0+ Plantation yet, and at least one 0-0 or 1-0 farm!
            if (is_farm & (p1_i >= 2)).any():
                continue
            cand_farms = np.flatnonzero(is_farm & (p1_i <= 1) & (p2_i == 0))
            if cand_farms.size == 0:
                continue
            f_slot = int(cand_farms[0])
            d_slots = np.flatnonzero(is_dart)
            d_slot = int(d_slots[0]) if d_slots.size > 0 else -1

            out_obs.append(obs_f32[i].copy())
            out_tm.append(tm_np[i].copy())
            out_pm.append(pm_np[i].copy())
            out_farm_slot.append(f_slot)
            out_dart_slot.append(d_slot)
            out_h_act.append(h_act[:, i : i + 1, :].detach().cpu().clone())
            for k in critic_models:
                out_hcs[k].append(hcs[k][:, i : i + 1, :].detach().cpu().clone())
            last_cap_step[i] = step_i

        # Advance rollout policy + all critic hidden states synchronously
        tm_g = torch.from_numpy(tm_np).to(device=device)
        tm_g[:, 18:24] = False
        tm_g[:, 1:3] = False
        pm_g = torch.from_numpy(pm_np.view(np.int32)).to(device=device)
        pb_g = torch.from_numpy(pb_np.view(np.int64)).to(device=device)
        out_a = act_v5_batch(
            model=rollout_model,
            env=env,
            player_idx=0,
            env_indices_np=None,
            obs_actor_gpu=obs_act_g,
            obs_priv_gpu=None,
            tmask_gpu=tm_g,
            pmask_gpu=pm_g,
            place_bits_gpu=pb_g,
            map_ids_gpu=mi_g,
            awake_mask_gpu=None,
            awake_mask_cpu=None,
            h=h_act,
            hc=None,
            bit_masks_64=bm64,
            bit_masks_24=bm24,
            bit_masks_16=None,
            oracle_static_keys=ok_g,
            oracle_cand_xy=cxy_g,
            static_map_grid=None,
            z_gpu=None,
            greedy=False,
            compute_logp=False,
            amp_dtype=torch.float32,
            map_summaries=ms_g,
        )
        h_act = out_a["h"]
        for k, cm in critic_models.items():
            ms_c = ms_step if cm.map_summary_dim > 0 else None
            _, hcs[k] = cm.forward_critic_step(obs_g, hcs[k], z=None, map_summary=ms_c)

        env.step_v5_into_bf16(
            out_a["at_np"], out_a["arg1_np"], z_a2,
            None, None, None,
            obs_u16, tm_np, pm_np,
            rew_np, done_np, rnd_np, win_np, aw_np, dt_np,
            place_mode="oracle_ptr", cand_bits_p0=pb_np, map_ids=mi_np,
        )
        d_b = done_np > 0.5
        if d_b.any():
            d_g = torch.from_numpy(d_b).to(device=device)
            h_act[:, d_g, :] = 0.0
            for k in critic_models:
                hcs[k][:, d_g, :] = 0.0
            last_cap_step[d_b] = -999

    return {
        "obs": np.stack(out_obs, axis=0),
        "tm": np.stack(out_tm, axis=0),
        "pm": np.stack(out_pm, axis=0),
        "farm_slot": np.asarray(out_farm_slot, dtype=np.int64),
        "dart_slot": np.asarray(out_dart_slot, dtype=np.int64),
        "h_act": torch.cat(out_h_act, dim=1),
        "hcs": {k: torch.cat(v, dim=1) for k, v in out_hcs.items()},
        "map_summary_1": ms_g[0:1].detach().cpu(),
    }


@torch.no_grad()
def run_gate3_prior_bias_audit(
    flat_model: V5DFAGruPolicy,
    dec_u0_model: V5DFAGruPolicy,
    harvested: Dict[str, Any],
    device: torch.device,
    n_states: int = 64,
) -> Dict[str, Any]:
    """
    Gate #3: Exact Step-0 Prior-Bias Audit on legal/affordable Offside states (comparing flat vs decoupled_v1 u0).
    Measures exact joint action probability `P(act_type) * P(slot | act_type)` & pointer logits for:
      0-1/1-1, 0-2/2-2 VB, 0-3/2-3 Bank, 0-4/2-4 BIA, CollectBank (25%/75%/100%), 4-1/4-2 BRF, and P1/Dart controls.
    """
    n = min(int(n_states), int(harvested["obs"].shape[0]))
    base_obs = harvested["obs"][:n]
    base_tm = harvested["tm"][:n]
    base_pm = harvested["pm"][:n]
    f_slots = harvested["farm_slot"][:n]
    d_slots = harvested["dart_slot"][:n]
    h_act = harvested["h_act"][:, :n, :].to(device=device, dtype=torch.float32)
    ms_n = harvested["map_summary_1"].to(device=device, dtype=torch.float32).expand(n, -1)
    s2r_mask = build_sim2real_obs_mask(V5_OBS_DIM, device, torch.float32)

    def _eval_probe(
        name: str,
        *,
        target_kind: str,  # "farm" or "dart"
        pre_p1: int,
        pre_p2: int,
        cash_floor: float,
        act_type: int,
        verb_idx: int,
        bank_fill: float = 0.0,
        round_override: Optional[int] = None,
        check_cold_start: bool = False,
    ) -> Dict[str, Any]:
        obs_mod = base_obs.copy()
        tm_mod = base_tm.copy()
        pm_mod = base_pm.copy()
        slots_use = np.zeros((n,), dtype=np.int64)

        for i in range(n):
            if target_kind == "farm":
                sl = int(f_slots[i])
            else:
                sl = int(d_slots[i]) if int(d_slots[i]) >= 0 else ((int(f_slots[i]) + 1) % NUM_TOWER_SLOTS)
            slots_use[i] = sl
            off = OWN_TOWERS_START + sl * TOWER_FEAT_DIM
            obs_mod[i, off + 0] = 1.0
            obs_mod[i, off + 1] = 1.0 if target_kind == "dart" else 0.0
            obs_mod[i, off + 2] = 1.0 if target_kind == "farm" else 0.0
            obs_mod[i, off + 3] = 0.0
            if obs_mod[i, off + 4] <= 0.0:
                obs_mod[i, off + 4] = 0.30
                obs_mod[i, off + 5] = 0.45
            obs_mod[i, off + 6] = pre_p1 * 0.25
            obs_mod[i, off + 7] = pre_p2 * 0.25
            obs_mod[i, off + 10] = bank_fill if (target_kind == "farm" and pre_p2 >= 3) else 0.0
            if round_override is not None:
                obs_mod[i, 0] = float(round_override) / 40.0
            _set_cash_in_obs(obs_mod[i], max(_get_cash_from_obs(obs_mod[i]), cash_floor))
            _recompute_own_farm_econ_tail(obs_mod[i])

            # Ensure exact legal mask for this action & slot (wait1_only + disable_reserve)
            tm_mod[i, 1:3] = False
            tm_mod[i, 18:24] = False
            tm_mod[i, act_type] = True
            pm_mod[i, verb_idx] = np.uint32(int(pm_mod[i, verb_idx]) | (1 << sl))
            if act_type == ACT_COLLECT_BANK:
                # Only bank slots can be collected
                pm_mod[i, VERB_COLLECT_BANK] = np.uint32(1 << sl)
            elif target_kind == "farm":
                # Also make sure UpgradeP1 is legal when pre_p1 < 4 and not bank-locked
                if pre_p1 < 4 and not (pre_p1 >= 2 and pre_p2 >= 3):
                    tm_mod[i, ACT_UPGRADE_P1] = True
                    pm_mod[i, VERB_UPG_P1] = np.uint32(int(pm_mod[i, VERB_UPG_P1]) | (1 << sl))

        obs_g = torch.from_numpy(obs_mod).to(device=device, dtype=torch.float32)
        obs_act_g = apply_sim2real_obs_mask(obs_g, s2r_mask)
        tm_g = torch.from_numpy(tm_mod).to(device=device)
        pm_bits = torch.from_numpy(pm_mod.view(np.int32)).to(device=device)
        bm24 = _make_bit_masks_24(device)
        pm_bool = (pm_bits[:, verb_idx].unsqueeze(-1) & bm24) != 0  # (n, 24)
        sl_g = torch.from_numpy(slots_use).to(device=device)
        ar = torch.arange(n, device=device)

        def _forward_probs(m: V5DFAGruPolicy) -> Tuple[np.ndarray, np.ndarray, np.ndarray, torch.Tensor]:
            ms_use = ms_n if m.map_summary_dim > 0 else None
            tl, ho, _ = m.forward_actor_step(obs_act_g, h_act, z=None, map_summary=ms_use)
            tl_m = tl.float().masked_fill(~tm_g, -1e9)
            p_type = torch.softmax(tl_m, dim=-1)[:, act_type]
            verbs = torch.full((n,), verb_idx, dtype=torch.long, device=device)
            pl = m.tower_ptr_logits(ho, obs_act_g, verbs).float()
            pl_m = pl.masked_fill(~pm_bool, -1e9)
            p_slot = torch.softmax(pl_m, dim=-1)[ar, sl_g]
            p_joint = p_type * p_slot
            raw_slot_logit = pl[ar, sl_g]
            return (
                p_type.cpu().numpy(),
                p_joint.cpu().numpy(),
                raw_slot_logit.cpu().numpy(),
                tl_m,
            )

        pt_d, pj_d, rl_d, tl_d = _forward_probs(dec_u0_model)
        pt_f, pj_f, rl_f, tl_f = _forward_probs(flat_model)

        mean_pt = float(pt_d.mean())
        mean_pj = float(pj_d.mean())
        mean_rl = float(rl_d.mean())
        parity_diff = float(np.max(np.abs(pj_d - pj_f)))
        cold_flag = bool(check_cold_start and (mean_pj < 0.005))
        return {
            "probe": name,
            "mean_p_type_pct": round(100.0 * mean_pt, 4),
            "mean_p_joint_pct": round(100.0 * mean_pj, 4),
            "mean_slot_logit": round(mean_rl, 4),
            "max_step0_prob_diff_vs_flat": float(f"{parity_diff:.2e}"),
            "cold_start_lt_0p5pct": cold_flag,
        }

    probes = [
        _eval_probe("farm_00_to_01", target_kind="farm", pre_p1=0, pre_p2=0, cash_floor=500.0, act_type=ACT_UPGRADE_P2, verb_idx=VERB_UPG_P2),
        _eval_probe("farm_10_to_11", target_kind="farm", pre_p1=1, pre_p2=0, cash_floor=1600.0, act_type=ACT_UPGRADE_P2, verb_idx=VERB_UPG_P2),
        _eval_probe("farm_01_to_02_vb", target_kind="farm", pre_p1=0, pre_p2=1, cash_floor=4000.0, act_type=ACT_UPGRADE_P2, verb_idx=VERB_UPG_P2),
        _eval_probe("farm_21_to_22_vb", target_kind="farm", pre_p1=2, pre_p2=1, cash_floor=4000.0, act_type=ACT_UPGRADE_P2, verb_idx=VERB_UPG_P2),
        _eval_probe("farm_02_to_03_bank", target_kind="farm", pre_p1=0, pre_p2=2, cash_floor=3200.0, act_type=ACT_UPGRADE_P2, verb_idx=VERB_UPG_P2, round_override=12, check_cold_start=True),
        _eval_probe("farm_22_to_23_bank", target_kind="farm", pre_p1=2, pre_p2=2, cash_floor=3200.0, act_type=ACT_UPGRADE_P2, verb_idx=VERB_UPG_P2, round_override=14, check_cold_start=True),
        _eval_probe("farm_03_to_04_bia", target_kind="farm", pre_p1=0, pre_p2=3, cash_floor=6200.0, act_type=ACT_UPGRADE_P2, verb_idx=VERB_UPG_P2, round_override=16, check_cold_start=True),
        _eval_probe("farm_23_to_24_bia", target_kind="farm", pre_p1=2, pre_p2=3, cash_floor=6200.0, act_type=ACT_UPGRADE_P2, verb_idx=VERB_UPG_P2, round_override=18, check_cold_start=True),
        _eval_probe("collect_bank_25pct", target_kind="farm", pre_p1=0, pre_p2=3, cash_floor=1000.0, act_type=ACT_COLLECT_BANK, verb_idx=VERB_COLLECT_BANK, bank_fill=0.25, round_override=15, check_cold_start=True),
        _eval_probe("collect_bank_75pct", target_kind="farm", pre_p1=0, pre_p2=3, cash_floor=1000.0, act_type=ACT_COLLECT_BANK, verb_idx=VERB_COLLECT_BANK, bank_fill=0.75, round_override=17, check_cold_start=True),
        _eval_probe("collect_bank_100pct", target_kind="farm", pre_p1=0, pre_p2=3, cash_floor=1000.0, act_type=ACT_COLLECT_BANK, verb_idx=VERB_COLLECT_BANK, bank_fill=1.00, round_override=18, check_cold_start=True),
        _eval_probe("collect_bia_100pct", target_kind="farm", pre_p1=0, pre_p2=4, cash_floor=2000.0, act_type=ACT_COLLECT_BANK, verb_idx=VERB_COLLECT_BANK, bank_fill=1.00, round_override=22, check_cold_start=True),
        _eval_probe("brf_40_to_41", target_kind="farm", pre_p1=4, pre_p2=0, cash_floor=4000.0, act_type=ACT_UPGRADE_P2, verb_idx=VERB_UPG_P2, round_override=22),
        _eval_probe("brf_41_to_42", target_kind="farm", pre_p1=4, pre_p2=1, cash_floor=4000.0, act_type=ACT_UPGRADE_P2, verb_idx=VERB_UPG_P2, round_override=22),
        _eval_probe("ctrl_farm_00_to_10", target_kind="farm", pre_p1=0, pre_p2=0, cash_floor=500.0, act_type=ACT_UPGRADE_P1, verb_idx=VERB_UPG_P1),
        _eval_probe("ctrl_farm_10_to_20", target_kind="farm", pre_p1=1, pre_p2=0, cash_floor=1600.0, act_type=ACT_UPGRADE_P1, verb_idx=VERB_UPG_P1),
        _eval_probe("ctrl_farm_20_to_30", target_kind="farm", pre_p1=2, pre_p2=0, cash_floor=3500.0, act_type=ACT_UPGRADE_P1, verb_idx=VERB_UPG_P1, round_override=12),
        _eval_probe("ctrl_farm_30_to_40", target_kind="farm", pre_p1=3, pre_p2=0, cash_floor=13000.0, act_type=ACT_UPGRADE_P1, verb_idx=VERB_UPG_P1, round_override=20),
        _eval_probe("ctrl_dart_02_to_03", target_kind="dart", pre_p1=0, pre_p2=2, cash_floor=600.0, act_type=ACT_UPGRADE_P2, verb_idx=VERB_UPG_P2),
    ]
    cold_flags = [p["probe"] for p in probes if p["cold_start_lt_0p5pct"]]
    max_parity = max(p["max_step0_prob_diff_vs_flat"] for p in probes)
    return {
        "n_states": n,
        "max_step0_prob_diff_vs_flat": float(f"{max_parity:.2e}"),
        "cold_start_flags_lt_0p5pct": cold_flags,
        "probes": {p["probe"]: p for p in probes},
    }


@torch.no_grad()
def harvest_lategame_brf_states(
    archive_path: str = DEFAULT_LATEGAME_ARCHIVE,
    *,
    min_round: int = 20,
    max_round: int = 26,
    device: torch.device,
    expected_sim_hash: str = EXPECTED_SIM_HASH,
) -> Dict[str, Any]:
    """
    Harvests authentic late-game R20-R26 Offside states directly from a frozen `BTDBARCHv1`
    fork archive (default: `data/fork_archives/offside_v2026_5_r18_28_brf_gz_eval.btdbarch`)
    with 0-tick exact V5 observation extraction (`extract_obs_v5_into_bf16`).

    Keeps every R20-R26 state where P0 has >= 1 Banana Farm, selecting the highest-tier own
    farm slot `(p1, p2)` (prioritizing real 4-x BRFs, then 3-x Factories, then 2-x Plantations).
    """
    snaps, _hdr = load_fork_archive(
        archive_path,
        expected_sim_hash=expected_sim_hash,
        min_round=int(min_round),
        max_round=int(max_round),
    )
    n_total = len(snaps)
    if n_total == 0:
        raise ValueError(f"No R{min_round}-R{max_round} snapshots found in {archive_path}")

    env = btdb_env.VecOffsideEnv(
        "data", n_total, 6, 20000, BOT_MODE_DFA_REF, 0.0, False, [OFFSIDE_MAP], 0, True, False, 202611
    )
    env.set_disable_reserve(True)
    env.set_wait1_only(True)
    if hasattr(env, "set_forbid_subbrf_farm_p2"):
        env.set_forbid_subbrf_farm_p2(False)

    cf_np, _cxy_np = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
    cf_g = torch.from_numpy(cf_np).to(device=device, dtype=torch.float32)
    ms_1 = build_cand_map_summary(cf_g).to(device=device, dtype=torch.float32)[0:1].detach().cpu()

    obs_u16 = np.empty((n_total, V5_OBS_DIM), dtype=np.uint16)
    tm_np = np.empty((n_total, V5_NUM_TYPES), dtype=np.bool_)
    pm_np = np.empty((n_total, V5_NUM_PTR_TYPES), dtype=np.uint32)
    pb_np = np.empty((n_total, 3, 2), dtype=np.uint64)
    mi_np = np.zeros((n_total,), dtype=np.int64)

    env.reset_v5_into_bf16(
        obs_u16, tm_np, pm_np, place_mode="oracle_ptr", cand_bits_p0=pb_np, map_ids=mi_np
    )
    for i, sn in enumerate(snaps):
        env.restore_env(i, sn)
    env.extract_obs_v5_into_bf16(
        obs_u16, tm_np, pm_np, place_mode="oracle_ptr", cand_bits_p0=pb_np, map_ids=mi_np
    )

    obs_f32 = (obs_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
    tw_all = obs_f32[:, OWN_TOWERS_START : OWN_TOWERS_START + NUM_TOWER_SLOTS * TOWER_FEAT_DIM].reshape(
        n_total, NUM_TOWER_SLOTS, TOWER_FEAT_DIM
    )

    keep_obs: List[np.ndarray] = []
    keep_slots: List[int] = []
    keep_rounds: List[int] = []
    keep_orig_p1: List[int] = []
    keep_orig_p2: List[int] = []

    for i in range(n_total):
        tw_i = tw_all[i]
        is_farm = (tw_i[:, 0] > 0.5) & (tw_i[:, 2] > 0.5)
        if not is_farm.any():
            continue
        p1_i = np.rint(tw_i[:, 6] * 4.0).astype(np.int32)
        p2_i = np.rint(tw_i[:, 7] * 4.0).astype(np.int32)
        f_idxs = np.flatnonzero(is_farm)
        best_slot = int(max(f_idxs, key=lambda s: (int(p1_i[s]), int(p2_i[s]))))
        keep_obs.append(obs_f32[i].copy())
        keep_slots.append(best_slot)
        keep_rounds.append(int(snaps[i].round))
        keep_orig_p1.append(int(p1_i[best_slot]))
        keep_orig_p2.append(int(p2_i[best_slot]))

    if not keep_obs:
        raise ValueError(f"No R{min_round}-R{max_round} states with own Banana Farms found in {archive_path}")

    orig_p1_arr = np.asarray(keep_orig_p1, dtype=np.int64)
    return {
        "archive_path": str(archive_path),
        "min_round": int(min_round),
        "max_round": int(max_round),
        "n_total_snaps": int(n_total),
        "n_farm_states": len(keep_obs),
        "n_real_brf_states": int((orig_p1_arr >= 4).sum()),
        "obs": np.stack(keep_obs, axis=0),
        "farm_slot": np.asarray(keep_slots, dtype=np.int64),
        "rounds": np.asarray(keep_rounds, dtype=np.int64),
        "orig_p1": orig_p1_arr,
        "orig_p2": np.asarray(keep_orig_p2, dtype=np.int64),
        "map_summary_1": ms_1,
    }


def _pack_dv_decomposition(
    dv_net: np.ndarray,
    dv_gross: np.ndarray,
    dv_cash_only: np.ndarray,
    *,
    cost: float,
    n_boot: int,
    seed: int,
) -> Dict[str, Any]:
    """
    Packs backward-compatible `dV_net` top-level keys (`n`, `mean`, `median`, `ci95`, `pct_pos`)
    alongside explicit `dV_net`, `dV_gross` ($0 cash deducted), and `dV_cash_only` diagnostics.
    """
    s_net = _bootstrap_mean_ci(dv_net, n_boot=n_boot, seed=seed)
    s_gross = _bootstrap_mean_ci(dv_gross, n_boot=n_boot, seed=seed + 1000)
    s_cash = _bootstrap_mean_ci(dv_cash_only, n_boot=n_boot, seed=seed + 2000)
    out = dict(s_net)
    out["cost"] = round(float(cost), 2)
    out["dV_net"] = s_net
    out["dV_gross"] = s_gross
    out["dV_cash_only"] = s_cash
    return out


@torch.no_grad()
def run_gate4_counterfactual_dv_probe(
    critic_models: Dict[str, V5DFAGruPolicy],
    harvested: Dict[str, Any],
    device: torch.device,
    n_boot: int = 5000,
    *,
    lategame_harvested: Optional[Dict[str, Any]] = None,
    lategame_archive: Optional[str] = DEFAULT_LATEGAME_ARCHIVE,
    lategame_min_round: int = 20,
    lategame_max_round: int = 26,
) -> Dict[str, Any]:
    """
    Gate #4: Exact single-step counterfactual critic dV = V(s') - V(s) on 400 real A_pre20_only states
    (synced critic hidden states `hc`) PLUS authentic late-game R20-R26 BRF states from
    `offside_v2026_5_r18_28_brf_gz_eval.btdbarch`.

    For every counterfactual upgrade, reports:
      - `dV_net` (top-level keys `mean`/`median`/`ci95`/`pct_pos` preserved for 100% backward compat)
      - `dV_gross` (upgrade applied with $0 cash deducted -> pure economic value)
      - `dV_cash_only` (tower unchanged, $cost cash deducted -> pure cash-cushion opportunity cost)
    """
    base_obs = harvested["obs"]
    f_slots = harvested["farm_slot"]
    d_slots = harvested["dart_slot"]
    n = int(base_obs.shape[0])
    ms_n = harvested["map_summary_1"].to(device=device, dtype=torch.float32).expand(n, -1)

    # Probe spec: (name, kind, pre_p1, pre_p2, post_p1, post_p2, cost, round_override)
    specs = [
        ("farm_00_to_01", "farm", 0, 0, 0, 1, 250.0, None),
        ("farm_10_to_11", "farm", 1, 0, 1, 1, 250.0, None),
        ("farm_00_to_10", "farm", 0, 0, 1, 0, 400.0, None),
        ("farm_10_to_20", "farm", 1, 0, 2, 0, 1500.0, None),
        ("farm_20_to_30", "farm", 2, 0, 3, 0, 3200.0, 12),
        ("farm_02_to_03_bank", "farm", 0, 2, 0, 3, 2800.0, 12),
        ("farm_03_to_04_bia", "farm", 0, 3, 0, 4, 5700.0, 16),
        ("brf_40_to_42", "farm", 4, 0, 4, 2, 3750.0, 22),
        ("brf_41_to_42", "farm", 4, 1, 4, 2, 3500.0, 22),
        ("dart_02_to_03_trip", "dart", 0, 2, 0, 3, 475.0, None),
    ]

    results: Dict[str, Dict[str, Any]] = {k: {} for k in critic_models}
    for s_idx, (pname, kind, pre_p1, pre_p2, post_p1, post_p2, cost, r_ov) in enumerate(specs):
        obs_pre = base_obs.copy()
        obs_post_net = base_obs.copy()
        obs_post_gross = base_obs.copy()
        obs_cash_only = base_obs.copy()
        for i in range(n):
            sl = int(f_slots[i]) if kind == "farm" else (
                int(d_slots[i]) if int(d_slots[i]) >= 0 else ((int(f_slots[i]) + 1) % NUM_TOWER_SLOTS)
            )
            off = OWN_TOWERS_START + sl * TOWER_FEAT_DIM
            for arr, p1, p2 in (
                (obs_pre, pre_p1, pre_p2),
                (obs_post_net, post_p1, post_p2),
                (obs_post_gross, post_p1, post_p2),
                (obs_cash_only, pre_p1, pre_p2),
            ):
                arr[i, off + 0] = 1.0
                arr[i, off + 1] = 1.0 if kind == "dart" else 0.0
                arr[i, off + 2] = 1.0 if kind == "farm" else 0.0
                arr[i, off + 3] = 0.0
                if arr[i, off + 4] <= 0.0:
                    arr[i, off + 4] = 0.30
                    arr[i, off + 5] = 0.45
                arr[i, off + 6] = p1 * 0.25
                arr[i, off + 7] = p2 * 0.25
                arr[i, off + 10] = 0.0
                if r_ov is not None:
                    arr[i, 0] = float(r_ov) / 40.0
            c_pre = max(_get_cash_from_obs(obs_pre[i]), cost + 250.0)
            c_post = max(0.0, c_pre - cost)
            _set_cash_in_obs(obs_pre[i], c_pre)
            _set_cash_in_obs(obs_post_net[i], c_post)
            _set_cash_in_obs(obs_post_gross[i], c_pre)
            _set_cash_in_obs(obs_cash_only[i], c_post)
            _recompute_own_farm_econ_tail(obs_pre[i])
            _recompute_own_farm_econ_tail(obs_post_net[i])
            _recompute_own_farm_econ_tail(obs_post_gross[i])
            _recompute_own_farm_econ_tail(obs_cash_only[i])

        pre_g = torch.from_numpy(obs_pre).to(device=device, dtype=torch.float32)
        post_net_g = torch.from_numpy(obs_post_net).to(device=device, dtype=torch.float32)
        post_gross_g = torch.from_numpy(obs_post_gross).to(device=device, dtype=torch.float32)
        cash_only_g = torch.from_numpy(obs_cash_only).to(device=device, dtype=torch.float32)

        for mk, cm in critic_models.items():
            hc_k = harvested["hcs"][mk].to(device=device, dtype=torch.float32)
            ms_use = ms_n if cm.map_summary_dim > 0 else None
            v_pre = cm.value_from_raw(cm.forward_critic_step(pre_g, hc_k, z=None, map_summary=ms_use)[0]).cpu().numpy()
            v_post_net = cm.value_from_raw(cm.forward_critic_step(post_net_g, hc_k, z=None, map_summary=ms_use)[0]).cpu().numpy()
            v_post_gross = cm.value_from_raw(cm.forward_critic_step(post_gross_g, hc_k, z=None, map_summary=ms_use)[0]).cpu().numpy()
            v_cash_only = cm.value_from_raw(cm.forward_critic_step(cash_only_g, hc_k, z=None, map_summary=ms_use)[0]).cpu().numpy()
            results[mk][pname] = _pack_dv_decomposition(
                v_post_net - v_pre,
                v_post_gross - v_pre,
                v_cash_only - v_pre,
                cost=cost,
                n_boot=n_boot,
                seed=10101 + s_idx,
            )

    # Late-game R20-R26 BRF probe on real states from offside_v2026_5_r18_28_brf_gz_eval.btdbarch
    lg_data = lategame_harvested
    if lg_data is None and lategame_archive and Path(lategame_archive).exists():
        lg_data = harvest_lategame_brf_states(
            lategame_archive,
            min_round=lategame_min_round,
            max_round=lategame_max_round,
            device=device,
        )

    lategame_meta: Optional[Dict[str, Any]] = None
    if lg_data is not None:
        lg_obs = lg_data["obs"]
        lg_slots = lg_data["farm_slot"]
        lg_rounds = lg_data["rounds"]
        lg_orig_p1 = lg_data["orig_p1"]
        n_lg = int(lg_obs.shape[0])
        ms_lg = lg_data["map_summary_1"].to(device=device, dtype=torch.float32).expand(n_lg, -1)
        real_4x_mask = lg_orig_p1 >= 4
        r20_24_mask = lg_rounds <= 24
        r25_26_mask = lg_rounds >= 25

        lategame_specs = [
            ("brf_40_to_42_lategame", 4, 0, 4, 2, 3750.0),
            ("brf_41_to_42_lategame", 4, 1, 4, 2, 3500.0),
        ]
        for lg_idx, (pname, pre_p1, pre_p2, post_p1, post_p2, cost) in enumerate(lategame_specs):
            obs_pre = lg_obs.copy()
            obs_post_net = lg_obs.copy()
            obs_post_gross = lg_obs.copy()
            obs_cash_only = lg_obs.copy()
            for i in range(n_lg):
                off = OWN_TOWERS_START + int(lg_slots[i]) * TOWER_FEAT_DIM
                for arr, p1, p2 in (
                    (obs_pre, pre_p1, pre_p2),
                    (obs_post_net, post_p1, post_p2),
                    (obs_post_gross, post_p1, post_p2),
                    (obs_cash_only, pre_p1, pre_p2),
                ):
                    arr[i, off + 0] = 1.0
                    arr[i, off + 1] = 0.0
                    arr[i, off + 2] = 1.0
                    arr[i, off + 3] = 0.0
                    arr[i, off + 6] = p1 * 0.25
                    arr[i, off + 7] = p2 * 0.25
                    arr[i, off + 10] = 0.0
                c_pre = max(_get_cash_from_obs(obs_pre[i]), cost + 250.0)
                c_post = max(0.0, c_pre - cost)
                _set_cash_in_obs(obs_pre[i], c_pre)
                _set_cash_in_obs(obs_post_net[i], c_post)
                _set_cash_in_obs(obs_post_gross[i], c_pre)
                _set_cash_in_obs(obs_cash_only[i], c_post)
                _recompute_own_farm_econ_tail(obs_pre[i])
                _recompute_own_farm_econ_tail(obs_post_net[i])
                _recompute_own_farm_econ_tail(obs_post_gross[i])
                _recompute_own_farm_econ_tail(obs_cash_only[i])

            pre_g = torch.from_numpy(obs_pre).to(device=device, dtype=torch.float32)
            post_net_g = torch.from_numpy(obs_post_net).to(device=device, dtype=torch.float32)
            post_gross_g = torch.from_numpy(obs_post_gross).to(device=device, dtype=torch.float32)
            cash_only_g = torch.from_numpy(obs_cash_only).to(device=device, dtype=torch.float32)

            for mk, cm in critic_models.items():
                hc_lg = cm.init_critic_hidden(n_lg, device, dtype=torch.float32)
                ms_use = ms_lg if cm.map_summary_dim > 0 else None
                v_pre = cm.value_from_raw(cm.forward_critic_step(pre_g, hc_lg, z=None, map_summary=ms_use)[0]).cpu().numpy()
                v_post_net = cm.value_from_raw(cm.forward_critic_step(post_net_g, hc_lg, z=None, map_summary=ms_use)[0]).cpu().numpy()
                v_post_gross = cm.value_from_raw(cm.forward_critic_step(post_gross_g, hc_lg, z=None, map_summary=ms_use)[0]).cpu().numpy()
                v_cash_only = cm.value_from_raw(cm.forward_critic_step(cash_only_g, hc_lg, z=None, map_summary=ms_use)[0]).cpu().numpy()
                dvn = v_post_net - v_pre
                dvg = v_post_gross - v_pre
                dvc = v_cash_only - v_pre
                entry = _pack_dv_decomposition(
                    dvn, dvg, dvc, cost=cost, n_boot=n_boot, seed=20201 + lg_idx
                )
                entry["subsets"] = {
                    "real_4x_brf": _pack_dv_decomposition(
                        dvn[real_4x_mask], dvg[real_4x_mask], dvc[real_4x_mask],
                        cost=cost, n_boot=n_boot, seed=20301 + lg_idx,
                    ),
                    "r20_24": _pack_dv_decomposition(
                        dvn[r20_24_mask], dvg[r20_24_mask], dvc[r20_24_mask],
                        cost=cost, n_boot=n_boot, seed=20401 + lg_idx,
                    ),
                    "r25_26": _pack_dv_decomposition(
                        dvn[r25_26_mask], dvg[r25_26_mask], dvc[r25_26_mask],
                        cost=cost, n_boot=n_boot, seed=20501 + lg_idx,
                    ),
                }
                results[mk][pname] = entry

        lategame_meta = {
            "archive": str(lg_data["archive_path"]),
            "min_round": int(lg_data["min_round"]),
            "max_round": int(lg_data["max_round"]),
            "n_total_snaps": int(lg_data["n_total_snaps"]),
            "n_states": int(n_lg),
            "n_real_brf_states": int(lg_data["n_real_brf_states"]),
            "n_r20_24_states": int(r20_24_mask.sum()),
            "n_r25_26_states": int(r25_26_mask.sum()),
        }

    # Evaluate Gate #4 pass checks on dec_u100 (backward compatible)
    dec_key = "dec_u100" if "dec_u100" in results else list(results.keys())[-1]
    flat_key = "flat_s8" if "flat_s8" in results else list(results.keys())[0]
    dec_res = results[dec_key]
    flat_res = results[flat_key]
    checks = {
        "dv_00_01_le_0": dec_res["farm_00_to_01"]["mean"] <= 0.002 and dec_res["farm_00_to_01"]["pct_pos"] < flat_res["farm_00_to_01"]["pct_pos"],
        "dv_10_11_le_0": dec_res["farm_10_to_11"]["mean"] <= 0.002 and dec_res["farm_10_to_11"]["pct_pos"] < flat_res["farm_10_to_11"]["pct_pos"],
        "dv_00_10_gt_0": dec_res["farm_00_to_10"]["mean"] > 0.0 and dec_res["farm_00_to_10"]["mean"] > dec_res["farm_00_to_01"]["mean"],
        "dv_10_20_gt_0": dec_res["farm_10_to_20"]["mean"] > 0.0 and dec_res["farm_10_to_20"]["mean"] > dec_res["farm_10_to_11"]["mean"],
        "dv_20_30_gt_0": dec_res["farm_20_to_30"]["mean"] > 0.0,
        "dv_bank_gt_01": dec_res["farm_02_to_03_bank"]["mean"] > dec_res["farm_00_to_01"]["mean"],
        "dv_bia_gt_01": dec_res["farm_03_to_04_bia"]["mean"] > dec_res["farm_00_to_01"]["mean"],
        "dv_brf_40_42_gt_0": dec_res["brf_40_to_42"]["mean"] > 0.0,
        "dv_brf_41_42_gt_0": dec_res["brf_41_to_42"]["mean"] > 0.0,
        "dv_trip_dart_gt_0": dec_res["dart_02_to_03_trip"]["mean"] > 0.0,
    }
    out_payload: Dict[str, Any] = {
        "n_states": n,
        "models": results,
        "checks": checks,
        "all_passed": all(checks.values()),
    }
    if lategame_meta is not None:
        out_payload["lategame_brf_meta"] = lategame_meta
    return out_payload


def _run_20g_rollout_comparison(
    ckpt_path: str,
    label: str,
    device: torch.device,
    seed: int = 180010,
    n_games: int = 20,
) -> Dict[str, Any]:
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    s2r = build_sim2real_obs_mask(V5_OBS_DIM, device, amp_dtype)
    pol = load_v5_policy(
        ckpt_path,
        label_override=label,
        device=device,
        amp_dtype=amp_dtype,
        expected_sim_hash=EXPECTED_SIM_HASH,
        allow_hash_mismatch=False,
    )
    res_dfa, st_dfa = eval_vs_bot(
        pol,
        bot_mode=BOT_MODE_DFA_REF,
        offside_map_path=OFFSIDE_MAP,
        data_dir="data",
        n_games=n_games,
        batch_size=min(n_games, 20),
        frame_skip=6,
        max_ticks=20000,
        greedy=False,
        sim2real_mask=s2r,
        device=device,
        amp_dtype=amp_dtype,
        seed=seed,
        n_boot=2000,
        use_cuda_graph=(device.type == "cuda"),
    )
    res_r13, st_r13 = eval_vs_bot(
        pol,
        bot_mode=BOT_MODE_R13_PUNISHER,
        offside_map_path=OFFSIDE_MAP,
        data_dir="data",
        n_games=n_games,
        batch_size=min(n_games, 20),
        frame_skip=6,
        max_ticks=20000,
        greedy=False,
        sim2real_mask=s2r,
        device=device,
        amp_dtype=amp_dtype,
        seed=seed + 100,
        n_boot=2000,
        use_cuda_graph=(device.type == "cuda"),
    )
    pooled_t = summarize_telemetry(GameTelemetryStore.concat([st_dfa, st_r13]))
    return {
        "label": label,
        "tower_encoder_mode": pol.meta.get("tower_encoder_mode", "flat"),
        "dfa_ref_wr_pct": res_dfa["wr_pct"],
        "r13_punisher_wr_pct": res_r13["wr_pct"],
        "pooled_telemetry": pooled_t,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage-10.0 Gate #3 & Gate #4 Probe")
    ap.add_argument("--src-ckpt", default=DEFAULT_SRC_CKPT)
    ap.add_argument("--league-dir", default=DEFAULT_LEAGUE_DIR)
    ap.add_argument("--probe-dir", default="checkpoints_stage10_probe")
    ap.add_argument("--out-json", default="logs/stage10_probe/critic_dv_gate.json")
    ap.add_argument("--updates", type=int, default=100)
    ap.add_argument("--critic-warmup", type=int, default=60)
    ap.add_argument("--n-states", type=int, default=400)
    ap.add_argument("--eval-games", type=int, default=20)
    ap.add_argument("--skip-train", action="store_true", default=False)
    ap.add_argument("--keep-ckpts", action="store_true", default=False)
    ap.add_argument("--seed", type=int, default=10101)
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--probe-ckpt", default="", help="Optional existing checkpoint to probe directly (skips training)")
    ap.add_argument("--lategame-archive", default=DEFAULT_LATEGAME_ARCHIVE)
    ap.add_argument("--lategame-min-round", type=int, default=20)
    ap.add_argument("--lategame-max-round", type=int, default=26)
    args = ap.parse_args()

    t0 = time.perf_counter()
    if args.device == "cpu":
        device = torch.device("cpu")
    elif args.device == "cuda":
        device = torch.device("cuda")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sim_h = str(btdb_env.sim_hash("data"))
    assert sim_h == EXPECTED_SIM_HASH, f"sim_hash drift: {sim_h} != {EXPECTED_SIM_HASH}"

    use_direct_probe_ckpt = bool(str(args.probe_ckpt).strip())
    probe_dir = Path(args.probe_dir)
    if not use_direct_probe_ckpt:
        probe_dir.mkdir(parents=True, exist_ok=True)
    out_json_path = Path(args.out_json)
    out_json_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Load source flat Stage-8 model & expand to decoupled_v1 u0
    print(f"[STAGE10-PROBE] Loading flat source: {args.src_ckpt} (device={device})", flush=True)
    flat_model, src_ckpt = load_v5_model(
        args.src_ckpt, device, expected_sim_hash=EXPECTED_SIM_HASH, allow_hash_mismatch=False
    )
    flat_model.eval()
    assert not bool(src_ckpt.get("forbid_subbrf_farm_p2", False)), "Source ckpt MUST be unmasked (forbid_subbrf_farm_p2=False)!"

    dec_u0 = V5DFAGruPolicy(
        obs_dim=flat_model.obs_dim,
        num_types=flat_model.num_types,
        spatial_arch=flat_model.spatial_arch,
        z_dim=flat_model.z_dim,
        hidden=flat_model.hidden,
        gru_dim=flat_model.gru_dim,
        ptr_dim=flat_model.ptr_dim,
        has_ep_locked_feature=flat_model.has_ep_locked_feature,
        map_summary_dim=flat_model.map_summary_dim,
        tower_encoder_mode="decoupled_v1",
    ).to(device).eval()
    load_decoupled_from_flat_strict_compat(
        dec_u0, flat_model.state_dict(), zero_critic_farm_p2_init=True, zero_actor_farm_p2_init=False
    )
    if not use_direct_probe_ckpt:
        u0_ckpt_path = probe_dir / "ckpt_u0.pt"
        save_v5_checkpoint(
            str(u0_ckpt_path), dec_u0, None, None, 0, 0, EXPECTED_SIM_HASH,
            extra={
                "tag": "stage10_probe_u0",
                "forbid_subbrf_farm_p2": False,
                "disable_reserve": True,
                "wait1_only": True,
            },
        )

    # 2. Run 100u Unrestricted Critic-Warmup + Pure RL (u1..u100, forbid_subbrf_farm_p2=False!)
    u100_ckpt_path = Path(args.probe_ckpt) if use_direct_probe_ckpt else (probe_dir / "latest.pt")
    t_train_start = time.perf_counter()
    if (not args.skip_train) and (not use_direct_probe_ckpt):
        print(
            f"[STAGE10-PROBE] Running {args.updates}u unrestricted decoupled_v1 training "
            f"(critic_warmup={args.critic_warmup}, forbid_subbrf_farm_p2=False, shaping=0.0)...",
            flush=True,
        )
        train_argv = [
            "--data-dir", "data",
            "--map-paths", OFFSIDE_MAP,
            "--save-dir", str(probe_dir),
            "--run-name", "stage10_probe_u100",
            "--spatial-arch", "oracle_ptr",
            "--tower-encoder-mode", "decoupled_v1",
            "--zero-critic-farm-p2-init",
            "--init-ckpt", str(args.src_ckpt),
            "--league-dir", str(args.league_dir),
            "--league-frac", "0.5",
            "--pfsp-k-sim", "6",
            "--pfsp-switch-every", "2",
            "--mode", "31",
            "--map-summary-dim", str(flat_model.map_summary_dim),
            "--num-envs", "512",
            "--rollout-steps", "256",
            "--updates", str(args.updates),
            "--critic-warmup-updates", str(args.critic_warmup),
            "--critic-lr", "5e-4",
            "--lr", "5e-5",
            "--lr-end", "2e-5",
            "--ent-coef", "0.004",
            "--ent-coef-end", "0.003",
            "--gae-lambda", "0.998",
            "--shaping", "0.0",
            "--sim2real",
            "--allow-hash-mismatch",
            "--log-every", "10",
            "--save-every", str(args.updates),
            "--seed", str(args.seed),
        ]
        t_args = parse_train_args(train_argv)
        assert not t_args.forbid_subbrf_farm_p2
        run_v5_training(t_args)
    train_elapsed_s = time.perf_counter() - t_train_start

    dec_u100, u100_meta = load_v5_model(
        str(u100_ckpt_path), device, expected_sim_hash=EXPECTED_SIM_HASH, allow_hash_mismatch=False
    )
    dec_u100.eval()
    if not use_direct_probe_ckpt:
        assert dec_u100.tower_encoder_mode == "decoupled_v1"
    assert not bool(u100_meta.get("forbid_subbrf_farm_p2", False))

    # 3. Harvest 400 authentic A_pre20_only Offside states with synced actor & critic hidden states
    print(f"[STAGE10-PROBE] Harvesting {args.n_states} real A_pre20_only Offside states...", flush=True)
    critic_map = {"flat_s8": flat_model, "dec_u0": dec_u0, "dec_u100": dec_u100}
    harvested = harvest_real_offside_states(
        flat_model, critic_map, target_n=int(args.n_states), device=device, seed=int(args.seed) + 7
    )
    print(f"[STAGE10-PROBE] Harvested {harvested['obs'].shape[0]} A_pre20_only states.", flush=True)

    lategame_harvested: Optional[Dict[str, Any]] = None
    if str(args.lategame_archive).strip() and Path(args.lategame_archive).exists():
        print(
            f"[STAGE10-PROBE] Harvesting real R{args.lategame_min_round}-R{args.lategame_max_round} "
            f"late-game BRF states from {args.lategame_archive}...",
            flush=True,
        )
        lategame_harvested = harvest_lategame_brf_states(
            args.lategame_archive,
            min_round=int(args.lategame_min_round),
            max_round=int(args.lategame_max_round),
            device=device,
            expected_sim_hash=sim_h,
        )
        print(
            f"[STAGE10-PROBE] Harvested {lategame_harvested['n_farm_states']} R{args.lategame_min_round}-"
            f"R{args.lategame_max_round} farm states ({lategame_harvested['n_real_brf_states']} native 4-x BRF).",
            flush=True,
        )

    # 4. Gate #3: Step-0 Prior-Bias Audit
    print("[STAGE10-PROBE] Running Gate #3: Step-0 Prior-Bias Audit...", flush=True)
    gate3 = run_gate3_prior_bias_audit(flat_model, dec_u0, harvested, device=device, n_states=64)
    print(
        f"[GATE-3] max_step0_prob_diff_vs_flat={gate3['max_step0_prob_diff_vs_flat']:.2e} | "
        f"cold_start_flags(<0.5%)={gate3['cold_start_flags_lt_0p5pct']}",
        flush=True,
    )
    for pk, pv in gate3["probes"].items():
        flag_s = "  <-- COLD_START (<0.5%)" if pv["cold_start_lt_0p5pct"] else ""
        print(
            f"  {pk:22s} | P(type)={pv['mean_p_type_pct']:7.3f}% | P(joint)={pv['mean_p_joint_pct']:7.3f}% | "
            f"slot_logit={pv['mean_slot_logit']:+7.3f}{flag_s}",
            flush=True,
        )

    # 5. Gate #4: Counterfactual Critic dV Probe (flat_s8 vs dec_u0 vs dec_u100)
    print("[STAGE10-PROBE] Running Gate #4: Counterfactual Critic dV Probe (A_pre20_only + R20-R26 BRF)...", flush=True)
    gate4_dv = run_gate4_counterfactual_dv_probe(
        critic_map,
        harvested,
        device=device,
        n_boot=5000,
        lategame_harvested=lategame_harvested,
        lategame_archive=args.lategame_archive,
        lategame_min_round=int(args.lategame_min_round),
        lategame_max_round=int(args.lategame_max_round),
    )
    probe_lbl = "probe_ckpt" if use_direct_probe_ckpt else "dec_u100"
    print(
        f"[GATE-4] Counterfactual Critic dV Summary (dV_net / dV_gross / dV_cash_only) [{probe_lbl}={u100_ckpt_path}]:",
        flush=True,
    )
    for pname in gate4_dv["models"]["flat_s8"].keys():
        f_r = gate4_dv["models"]["flat_s8"][pname]
        d0_r = gate4_dv["models"]["dec_u0"][pname]
        d1_r = gate4_dv["models"]["dec_u100"][pname]
        print(
            f"  {pname:22s} | flat_s8 net={f_r['mean']:+.5f} gross={f_r['dV_gross']['mean']:+.5f} | "
            f"dec_u0 net={d0_r['mean']:+.5f} gross={d0_r['dV_gross']['mean']:+.5f} | "
            f"{probe_lbl} net={d1_r['mean']:+.5f} ({d1_r['pct_pos']:5.1f}%>0) "
            f"gross={d1_r['dV_gross']['mean']:+.5f} ({d1_r['dV_gross']['pct_pos']:5.1f}%>0) "
            f"cash={d1_r['dV_cash_only']['mean']:+.5f}",
            flush=True,
        )
        if "subsets" in d1_r:
            rb = d1_r["subsets"]["real_4x_brf"]
            r20 = d1_r["subsets"]["r20_24"]
            r25 = d1_r["subsets"]["r25_26"]
            print(
                f"    -> {pname} subsets ({probe_lbl}): "
                f"real_4x_brf(n={rb['n']}): net={rb['mean']:+.5f} ({rb['pct_pos']:5.1f}%>0) gross={rb['dV_gross']['mean']:+.5f} ({rb['dV_gross']['pct_pos']:5.1f}%>0) cash={rb['dV_cash_only']['mean']:+.5f} | "
                f"R20-24(n={r20['n']}): net={r20['mean']:+.5f} gross={r20['dV_gross']['mean']:+.5f} | "
                f"R25-26(n={r25['n']}): net={r25['mean']:+.5f} gross={r25['dV_gross']['mean']:+.5f}",
                flush=True,
            )
    print(f"[GATE-4] Checks: {gate4_dv['checks']} -> all_passed={gate4_dv['all_passed']}", flush=True)

    # 6. 20g Live Rollout Farm Upgrade Breakdown (flat_s8 vs dec_u100)
    rollout_comparison: Dict[str, Any] = {}
    if int(args.eval_games) > 0:
        print(
            f"[STAGE10-PROBE] Running {args.eval_games}g DfaRef + {args.eval_games}g R13Punisher rollout comparison...",
            flush=True,
        )
        rollout_flat = _run_20g_rollout_comparison(
            args.src_ckpt, "flat_s8_flagship", device=device, seed=int(args.seed) + 500, n_games=int(args.eval_games)
        )
        rollout_dec = _run_20g_rollout_comparison(
            str(u100_ckpt_path), "decoupled_v1_u100", device=device, seed=int(args.seed) + 500, n_games=int(args.eval_games)
        )
        rollout_comparison = {
            "flat_s8_flagship": rollout_flat,
            "decoupled_v1_u100": rollout_dec,
        }
        for rblock in (rollout_flat, rollout_dec):
            pt = rblock["pooled_telemetry"]
            print(
                f"[ROLLOUT {rblock['label']}] DfaRef={rblock['dfa_ref_wr_pct']:.1f}% R13={rblock['r13_punisher_wr_pct']:.1f}% | "
                f"EF={pt['early_farm_pct']:.1f}% Max20+={pt['max_20_plus']:.2f} | "
                f"FP1(10/20/30/40)={pt['upg_f_00_10']:.2f}/{pt['upg_f_10_20']:.2f}/{pt['upg_f_20_30']:.2f}/{pt['upg_f_30_40']:.2f} | "
                f"Wasted(01_11={pt['upg_f_wasted_01_11']:.2f}, 21_31={pt['upg_f_wasted_21_31']:.2f}, strand={100.0*pt['stranded_x1_frac']:.1f}%) | "
                f"VB={pt['upg_f_vb_x2']:.2f} Bank={pt['upg_f_bank_x3']:.2f} BIA={pt['upg_f_bia_x4']:.2f} "
                f"CB={pt['collect_bank_cnt']:.2f} BRF(41/42)={pt['upg_f_brf_41']:.2f}/{pt['upg_f_brf_42']:.2f}",
                flush=True,
            )

    # Read training metrics tail for trend visibility
    train_metrics_tail: List[Dict[str, Any]] = []
    tm_path = probe_dir / "train_metrics.jsonl"
    if (not use_direct_probe_ckpt) and tm_path.exists():
        for line in tm_path.read_text(encoding="utf-8").strip().splitlines():
            if line.strip():
                train_metrics_tail.append(json.loads(line))

    payload = {
        "schema": "stage10_critic_dv_gate_v1",
        "sim_hash": sim_h,
        "src_ckpt": str(args.src_ckpt),
        "probe_ckpt": str(u100_ckpt_path),
        "league_dir": str(args.league_dir),
        "updates": int(args.updates),
        "critic_warmup_updates": int(args.critic_warmup),
        "forbid_subbrf_farm_p2": False,
        "shaping": 0.0,
        "train_elapsed_s": round(train_elapsed_s, 2),
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
        "gate3_prior_bias": gate3,
        "gate4_counterfactual_dv": gate4_dv,
        "rollout_comparison": rollout_comparison,
        "train_metrics_summary": [
            {
                "update": r["update"],
                "wr_pct": r["wr_pct"],
                "vf_loss": r["vf_loss"],
                "upg_f_00_10": r.get("upg_f_00_10", 0),
                "upg_f_10_20": r.get("upg_f_10_20", 0),
                "upg_f_20_30": r.get("upg_f_20_30", 0),
                "upg_f_wasted_01_11": r.get("upg_f_wasted_01_11", 0),
                "upg_f_wasted_21_31": r.get("upg_f_wasted_21_31", 0),
                "upg_f_vb_x2": r.get("upg_f_vb_x2", 0),
                "upg_f_bank_x3": r.get("upg_f_bank_x3", 0),
                "upg_f_bia_x4": r.get("upg_f_bia_x4", 0),
                "collect_bank_cnt": r.get("collect_bank_cnt", 0),
                "upg_f_brf_41": r.get("upg_f_brf_41", 0),
                "upg_f_brf_42": r.get("upg_f_brf_42", 0),
            }
            for r in train_metrics_tail
        ],
    }
    out_json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[STAGE10-PROBE] Saved full report -> {out_json_path}", flush=True)

    if (not args.keep_ckpts) and (not use_direct_probe_ckpt):
        shutil.rmtree(probe_dir, ignore_errors=True)
        print(f"[STAGE10-PROBE] Cleaned up temporary probe directory: {probe_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
