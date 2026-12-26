"""
Phase A — 5-Minute Strategic Reality Check (`scripts/eval_r10_reality_check.py`).

Runs 4 required diagnostics on GPU (`btdb-sim-v2026.5-parity`, `sim2real=True`, `T=1.0`,
`ep_locked=0.0` unlocked):
  - Part A1: 400 mirrored games each (`200` seeds x 2 seats) vs patched `DFAReferenceController`
             (`outscale` mode, Offside) for `v5_psro_g4_s1`, `v5_psro_g4_s2`, `exp_g4_self`,
             and `v5_randlock_anchor`.
  - Part A2: 20-game mirrored R11-R13 Kill-Forensics (`exp_g4_self` vs `v5_psro_g4_s1`,
             10 seeds x 2 seats, Offside) using exact pre-death `snapshot_env_bytes` state +
             rolling 15s action logs.
  - Part A3: 400 mirrored games each (`200` stratified R16-R28 snapshots x 2 seats) from
             `data/fork_archives/offside_v2026_4_r16_28_eval.btdbarch`:
             `v5_randlock_anchor` vs `v5_psro_g4_s1` and `v5_randlock_anchor` vs `exp_g4_self`.
  - Part A4: Zero-shot 10-map stress eval (`50` games/map x `10` diverse maps: `offside` + 9 OOD
             maps spanning short, medium, long, split-path, and water-heavy) for
             `v5_psro_g4_s1` and `v5_randlock_anchor` vs `Grandmaster` and `ProFarm`.

Saves raw JSON to `logs/r10_probes/phase_a_reality_check.json`.
"""

from __future__ import annotations

import argparse
import collections
import datetime as _dt
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("RAYON_NUM_THREADS", str(max(1, (os.cpu_count() or 12) - 1)))

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _import_v5_stack():
    """Retry-safe import in case rl/train_v5.py is being updated in parallel."""
    last_err: Optional[Exception] = None
    for attempt in range(4):
        try:
            import btdb_env
            import rl.train_v5 as tv5
            from scripts.build_fork_archive import load_fork_archive
            from scripts.eval_v5_scoreboard import _load_v5_for_eval, wilson_ci
            from scripts.test_dfa_feasibility import (
                ACT_ABILITY,
                ACT_BLOON_BOOST,
                ACT_SELL,
                ACT_SPIKES_AI_EXIT,
                ACT_SPIKES_SENT_EXIT,
                ACT_TOWER_BOOST,
                ACT_UPGRADE_P1,
                ACT_WAIT1,
                DFAReferenceController,
                _bf16_u16_to_f32,
                build_oracle_role_priority,
            )
            return (
                btdb_env,
                tv5,
                load_fork_archive,
                _load_v5_for_eval,
                wilson_ci,
                (
                    ACT_ABILITY,
                    ACT_BLOON_BOOST,
                    ACT_SELL,
                    ACT_SPIKES_AI_EXIT,
                    ACT_SPIKES_SENT_EXIT,
                    ACT_TOWER_BOOST,
                    ACT_UPGRADE_P1,
                    ACT_WAIT1,
                    DFAReferenceController,
                    _bf16_u16_to_f32,
                    build_oracle_role_priority,
                ),
            )
        except Exception as exc:
            last_err = exc
            if attempt < 3:
                time.sleep(2.0)
    raise RuntimeError(f"Failed importing V5 stack after retries: {last_err}") from last_err


(
    btdb_env,
    tv5,
    load_fork_archive,
    _load_v5_for_eval,
    wilson_ci,
    _dfa_imports,
) = _import_v5_stack()

(
    ACT_ABILITY,
    ACT_BLOON_BOOST,
    ACT_SELL,
    ACT_SPIKES_AI_EXIT,
    ACT_SPIKES_SENT_EXIT,
    ACT_TOWER_BOOST,
    ACT_UPGRADE_P1,
    ACT_WAIT1,
    DFAReferenceController,
    _bf16_u16_to_f32,
    build_oracle_role_priority,
) = _dfa_imports

DATA_DIR = "data"
OFFSIDE_MAP = "data/maps/offside.toml"
FORK_EVAL_ARCHIVE = "data/fork_archives/offside_v2026_4_r16_28_eval.btdbarch"
FRAME_SKIP = 6
MAX_TICKS = 20000
BOOT_RESAMPLES = 5000

TARGET_CKPTS: Dict[str, Path] = {
    "v5_psro_g4_s1": REPO_ROOT / "checkpoints_v5_nash_psro_r8/v5_psro_g4_s1/latest.pt",
    "v5_psro_g4_s2": REPO_ROOT / "checkpoints_v5_nash_psro_r8/v5_psro_g4_s2/latest.pt",
    "exp_g4_self": REPO_ROOT / "checkpoints_v5_nash_psro_r8/exp_g4_self/latest.pt",
    "v5_randlock_anchor": REPO_ROOT / "checkpoints_v5_nash_psro_r8/v5_randlock_anchor/latest.pt",
}

# 10 diverse maps: Offside reference + 9 OOD maps spanning short, medium, long, split-path, and water-heavy
STRESS_MAPS: List[Dict[str, Any]] = [
    {"slug": "offside", "path": "data/maps/offside.toml", "category": "baseline_ref", "rbs": 14.32, "lanes": 1},
    {"slug": "indoor_pools", "path": "data/maps/indoor_pools.toml", "category": "ultra_short_split_water", "rbs": 7.91, "lanes": 2},
    {"slug": "off_piste", "path": "data/maps/off_piste.toml", "category": "ultra_short_split_tight", "rbs": 8.65, "lanes": 2},
    {"slug": "zen_garden", "path": "data/maps/zen_garden.toml", "category": "short_classic", "rbs": 10.36, "lanes": 1},
    {"slug": "mountain_pass", "path": "data/maps/mountain_pass.toml", "category": "short_tight_land", "rbs": 10.46, "lanes": 1},
    {"slug": "hydro_dam", "path": "data/maps/hydro_dam.toml", "category": "medium_water_heavy", "rbs": 18.19, "lanes": 1},
    {"slug": "shipwreck", "path": "data/maps/shipwreck.toml", "category": "medium_extreme_water", "rbs": 19.13, "lanes": 1},
    {"slug": "yin_yang", "path": "data/maps/yin_yang.toml", "category": "medium_water_split", "rbs": 19.47, "lanes": 1},
    {"slug": "battle_river", "path": "data/maps/battle_river.toml", "category": "long_water_constrained", "rbs": 23.82, "lanes": 1},
    {"slug": "bloon_circles", "path": "data/maps/bloon_circles.toml", "category": "ultra_long_classic", "rbs": 33.10, "lanes": 1},
]

V5_ACTION_NAMES: List[str] = list(btdb_env.V5_ACTION_NAMES)
ACTION_IDX: Dict[str, int] = {name: i for i, name in enumerate(V5_ACTION_NAMES)}

IDX_SEND_GROUPED_RAINBOWS = ACTION_IDX["SendGroupedRainbows"]
IDX_SEND_GROUPED_ZEBRAS = ACTION_IDX["SendGroupedZebras"]
IDX_SEND_SPACED_LEADS = ACTION_IDX["SendSpacedLeads"]
IDX_SEND_REGROW_RAINBOWS = ACTION_IDX["SendRegrowRainbows"]
IDX_SEND_CAMO_REGROW_RAINBOWS = ACTION_IDX["SendCamoRegrowRainbows"]
IDX_SEND_CAMO_LEADS = ACTION_IDX["SendCamoLeads"]
IDX_SEND_FC_CERAMIC = ACTION_IDX["SendFastCooldownCeramic"]
IDX_SEND_MOAB = ACTION_IDX["SendMoab"]
IDX_SEND_FC_MOAB = ACTION_IDX["SendFastCooldownMoab"]
IDX_SEND_BFB = ACTION_IDX["SendBfb"]
IDX_SEND_FC_BFB = ACTION_IDX["SendFastCooldownBfb"]
IDX_SEND_ZOMG = ACTION_IDX["SendZomg"]
IDX_SEND_FC_ZOMG = ACTION_IDX["SendFastCooldownZomg"]


def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _log(msg: str) -> None:
    print(f"[{_utc_now()}][R10-PhaseA] {msg}", flush=True)


class CachedDFAReferenceController(DFAReferenceController):
    """Bit-exact subclass of DFAReferenceController caching quantized (x_norm, y_norm) -> sent_frac."""

    def __init__(
        self,
        role_priority: Dict[str, List[int]],
        cand_feats_map0: np.ndarray,
        mode: str = "outscale",
        close_round: int = 20,
    ) -> None:
        super().__init__(role_priority, cand_feats_map0, mode=mode, close_round=close_round)
        self._sf_cache: Dict[Tuple[float, float], float] = {}

    def _dart_sent_frac_lookup(self, x_norm: float, y_norm: float) -> float:
        key = (x_norm, y_norm)
        val = self._sf_cache.get(key)
        if val is None:
            val = super()._dart_sent_frac_lookup(x_norm, y_norm)
            self._sf_cache[key] = val
        return val


def paired_bootstrap_ci(
    records: List[Dict[str, Any]],
    pair_key: str = "seed",
    score_key: str = "score",
    n_resamples: int = BOOT_RESAMPLES,
    boot_seed: int = 20261001,
) -> Dict[str, float]:
    """Paired-by-seed (or paired-by-snapshot) 95% bootstrap CI over mirrored game scores."""
    by_pair: Dict[Any, List[float]] = collections.defaultdict(list)
    for r in records:
        by_pair[r[pair_key]].append(float(r[score_key]))
    pair_means = np.asarray([float(np.mean(v)) for v in by_pair.values()], dtype=np.float64)
    n_pairs = pair_means.size
    if n_pairs == 0:
        return {"mean_pct": 0.0, "ci95_lo_pct": 0.0, "ci95_hi_pct": 100.0, "n_pairs": 0}
    mean_val = float(pair_means.mean())
    rng = np.random.default_rng(int(boot_seed))
    idx = rng.integers(0, n_pairs, size=(int(n_resamples), n_pairs))
    boot_means = pair_means[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "mean_pct": round(100.0 * mean_val, 2),
        "ci95_lo_pct": round(100.0 * float(lo), 2),
        "ci95_hi_pct": round(100.0 * float(hi), 2),
        "n_pairs": int(n_pairs),
    }


def _count_own_farms_and_tiers(obs_f32: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized count of own (total_farms, plant_20+, repub_30+, brf_40+) from (B, V5_OBS_DIM) float32."""
    tw = obs_f32[:, tv5.OWN_TOWERS_START : tv5.OWN_TOWERS_END].reshape(-1, tv5.NUM_TOWER_SLOTS, tv5.TOWER_FEAT_DIM)
    is_farm = (tw[:, :, 0] > 0.5) & (tw[:, :, 2] > 0.5)
    p1 = np.rint(tw[:, :, 6] * 4.0).astype(np.int32)
    n_farm = is_farm.sum(axis=1).astype(np.int32)
    n_plant = (is_farm & (p1 >= 2)).sum(axis=1).astype(np.int32)
    n_repub = (is_farm & (p1 >= 3)).sum(axis=1).astype(np.int32)
    n_brf = (is_farm & (p1 >= 4)).sum(axis=1).astype(np.int32)
    return n_farm, n_plant, n_repub, n_brf


def _slot_is_kind(obs_f32_row: np.ndarray, slot: int, kind: int) -> bool:
    """Checks if own tower slot `slot` is present and matches kind (0=Dart, 1=Farm, 2=Ace)."""
    if slot < 0 or slot >= tv5.NUM_TOWER_SLOTS:
        return False
    b = tv5.OWN_TOWERS_START + slot * tv5.TOWER_FEAT_DIM
    return bool(obs_f32_row[b] > 0.5 and obs_f32_row[b + 1 + kind] > 0.5)


def _decode_snapshot_json(raw: bytes) -> Dict[str, Any]:
    idx = raw.index(b"{")
    return json.loads(raw[idx:].decode("utf-8"))


# =============================================================================
# PART A1: H2H vs Patched DFAReferenceController (400 mirrored games/model)
# =============================================================================

@torch.no_grad()
def run_part_a1_vs_dfa_ref(
    models: Dict[str, Any],
    metas: Dict[str, Dict[str, Any]],
    sim2real_mask: torch.Tensor,
    device: torch.device,
    amp_dtype: torch.dtype,
    n_seeds: int = 200,
    batch_size: int = 100,
    seed_base: int = 110001,
) -> Dict[str, Any]:
    _log(f"=== PART A1: H2H vs Patched DFAReferenceController ({n_seeds} seeds x 2 seats = {2*n_seeds} games/model) ===")
    bit_masks_64 = tv5._make_bit_masks_64(device)
    bit_masks_24 = tv5._make_bit_masks_24(device)
    bit_masks_16 = tv5._make_bit_masks_16(device)

    probe_env = btdb_env.VecOffsideEnv(
        DATA_DIR, 1, FRAME_SKIP, MAX_TICKS, 0, 0.0, False, [OFFSIDE_MAP], 0, True, False, 1
    )
    cf_probe, cxy_probe = probe_env.v5_oracle_table(tv5.V5_ORACLE_K_DEFAULT)
    cf_map0 = cf_probe[0].copy()
    role_prio = build_oracle_role_priority(OFFSIDE_MAP, DATA_DIR, cxy_probe[0], cf_map0)
    cand_feats_g = torch.from_numpy(cf_probe).to(device, dtype=amp_dtype)
    cand_xy_g = torch.from_numpy(cxy_probe).to(device, dtype=torch.float32)
    del probe_env

    results: Dict[str, Any] = {}
    for m_idx, (name, model) in enumerate(models.items()):
        t_m = time.perf_counter()
        meta = metas[name]
        oracle_keys = model.encode_oracle_static_keys(cand_feats_g)
        disable_reserve = bool(meta.get("disable_reserve", False))
        wait1_only_v5 = bool(meta.get("wait1_only", False))
        forbid_farm_v5 = bool(meta.get("forbid_farm", False))
        strat_z = str(meta.get("strategy_z", ""))

        ctrl = CachedDFAReferenceController(role_prio, cf_map0, mode="outscale", close_round=20)
        game_records: List[Dict[str, Any]] = []

        for v5_is_p0 in (True, False):
            v5_seat = 0 if v5_is_p0 else 1
            for ch_start in range(0, n_seeds, batch_size):
                B = min(batch_size, n_seeds - ch_start)
                cur_seed = seed_base + ch_start
                env = btdb_env.VecOffsideEnv(
                    DATA_DIR, B, FRAME_SKIP, MAX_TICKS, 0, 0.0, False, [OFFSIDE_MAP], 0, True, False, cur_seed
                )
                if disable_reserve:
                    env.set_disable_reserve(True)
                if wait1_only_v5:
                    env.set_wait1_only(True)

                z_gpu = (
                    tv5.make_strategy_z_tensor(strat_z, B, int(getattr(model, "z_dim", 0)), device, amp_dtype)
                    if strat_z
                    else None
                )

                obs0_np = np.empty((B, tv5.V5_OBS_DIM), dtype=np.uint16)
                tm0_np = np.empty((B, tv5.V5_NUM_TYPES), dtype=np.bool_)
                pm0_np = np.empty((B, tv5.V5_NUM_PTR_TYPES), dtype=np.uint32)
                cand0_np = np.empty((B, 3, 2), dtype=np.uint64)

                obs1_np = np.empty((B, tv5.V5_OBS_DIM), dtype=np.uint16)
                tm1_np = np.empty((B, tv5.V5_NUM_TYPES), dtype=np.bool_)
                pm1_np = np.empty((B, tv5.V5_NUM_PTR_TYPES), dtype=np.uint32)
                cand1_np = np.empty((B, 3, 2), dtype=np.uint64)

                rew_np = np.empty((B,), dtype=np.float32)
                done_np = np.empty((B,), dtype=np.float32)
                rnd_np = np.empty((B,), dtype=np.int32)
                win_np = np.empty((B,), dtype=np.int32)
                aw0_np = np.ones((B,), dtype=np.uint8)
                dt0_np = np.ones((B,), dtype=np.uint8)
                aw1_np = np.ones((B,), dtype=np.uint8)
                dt1_np = np.ones((B,), dtype=np.uint8)
                mids_np = np.empty((B,), dtype=np.int64)

                at_dfa = np.zeros((B,), dtype=np.int64)
                a1_dfa = np.zeros((B,), dtype=np.int64)
                a2_dfa = np.zeros((B,), dtype=np.int64)

                env.reset_v5_into_bf16(
                    obs0_np, tm0_np, pm0_np,
                    place_mode="oracle_ptr",
                    cand_bits_p0=cand0_np,
                    obs_p1=obs1_np,
                    type_mask_p1=tm1_np,
                    ptr_mask_p1=pm1_np,
                    cand_bits_p1=cand1_np,
                    map_ids=mids_np,
                )
                aw0_np.fill(1)
                aw1_np.fill(1)
                h_v5 = model.init_hidden(B, device, dtype=amp_dtype)
                finished = np.zeros(B, dtype=bool)

                # Per-game counters
                v5_max_farms = np.zeros(B, dtype=np.int32)
                v5_upg_farm_p1 = np.zeros(B, dtype=np.int32)
                v5_sells = np.zeros(B, dtype=np.int32)
                v5_act_counts = np.zeros((B, tv5.V5_NUM_TYPES), dtype=np.int32)

                dfa_max_farms = np.zeros(B, dtype=np.int32)
                dfa_max_plant = np.zeros(B, dtype=np.int32)
                dfa_max_repub = np.zeros(B, dtype=np.int32)
                dfa_max_brf = np.zeros(B, dtype=np.int32)
                dfa_upg_farm_p1 = np.zeros(B, dtype=np.int32)

                max_steps = (MAX_TICKS // FRAME_SKIP) + 16
                for _ in range(max_steps):
                    active = ~finished
                    if not active.any():
                        break

                    if v5_is_p0:
                        o_v5_u16, tm_v5, pm_v5, cb_v5, aw_v5 = obs0_np, tm0_np, pm0_np, cand0_np, aw0_np
                        o_dfa_u16, tm_dfa, pm_dfa, cb_dfa, aw_dfa = obs1_np, tm1_np, pm1_np, cand1_np, aw1_np
                    else:
                        o_v5_u16, tm_v5, pm_v5, cb_v5, aw_v5 = obs1_np, tm1_np, pm1_np, cand1_np, aw1_np
                        o_dfa_u16, tm_dfa, pm_dfa, cb_dfa, aw_dfa = obs0_np, tm0_np, pm0_np, cand0_np, aw0_np

                    o_v5_f32 = _bf16_u16_to_f32(o_v5_u16)
                    o_dfa_f32 = _bf16_u16_to_f32(o_dfa_u16)

                    # Track simultaneous farms on board for both sides
                    nf_v5, _, _, _ = _count_own_farms_and_tiers(o_v5_f32)
                    nf_dfa, np_dfa, nr_dfa, nb_dfa = _count_own_farms_and_tiers(o_dfa_f32)
                    v5_max_farms = np.where(active, np.maximum(v5_max_farms, nf_v5), v5_max_farms)
                    dfa_max_farms = np.where(active, np.maximum(dfa_max_farms, nf_dfa), dfa_max_farms)
                    dfa_max_plant = np.where(active, np.maximum(dfa_max_plant, np_dfa), dfa_max_plant)
                    dfa_max_repub = np.where(active, np.maximum(dfa_max_repub, nr_dfa), dfa_max_repub)
                    dfa_max_brf = np.where(active, np.maximum(dfa_max_brf, nb_dfa), dfa_max_brf)

                    # 1. DFAReferenceController decisions (CPU)
                    for i in range(B):
                        if finished[i] or aw_dfa[i] == 0:
                            at_dfa[i] = ACT_WAIT1
                            a1_dfa[i] = 0
                            a2_dfa[i] = 0
                            continue
                        a, x1, x2 = ctrl.act_single(o_dfa_f32[i], tm_dfa[i], pm_dfa[i], cb_dfa[i])
                        at_dfa[i] = a
                        a1_dfa[i] = x1
                        a2_dfa[i] = x2
                        if a == ACT_UPGRADE_P1 and _slot_is_kind(o_dfa_f32[i], x1, 1):
                            dfa_upg_farm_p1[i] += 1

                    # 2. V5 policy decisions (GPU, sim2real=True, T=1.0, ep_locked=0.0)
                    o_v5_priv = torch.from_numpy(o_v5_u16).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
                    o_v5_act = tv5.apply_sim2real_obs_mask(o_v5_priv, sim2real_mask)
                    tm_v5_g = torch.from_numpy(tm_v5).to(device, non_blocking=True)
                    if forbid_farm_v5:
                        tm_v5_g[:, 4] = False
                        tm_v5_g[:, 21] = False
                    if disable_reserve:
                        tm_v5_g[:, 18:24] = False
                    if wait1_only_v5:
                        tm_v5_g[:, 1:3] = False
                    pm_v5_g = torch.from_numpy(pm_v5.view(np.int32)).to(device, non_blocking=True)
                    cb_v5_g = torch.from_numpy(cb_v5.view(np.int64)).to(device, non_blocking=True)
                    mi_g = torch.from_numpy(mids_np).to(device, non_blocking=True)
                    aw_v5_bool = aw_v5 > 0
                    aw_v5_g = torch.from_numpy(aw_v5_bool).to(device, non_blocking=True)

                    out_v5 = tv5.act_v5_batch(
                        model=model,
                        env=env,
                        player_idx=v5_seat,
                        env_indices_np=None,
                        obs_actor_gpu=o_v5_act,
                        obs_priv_gpu=None,
                        tmask_gpu=tm_v5_g,
                        pmask_gpu=pm_v5_g,
                        place_bits_gpu=cb_v5_g,
                        map_ids_gpu=mi_g,
                        awake_mask_gpu=aw_v5_g,
                        h=h_v5,
                        hc=None,
                        bit_masks_64=bit_masks_64,
                        bit_masks_24=bit_masks_24,
                        bit_masks_16=bit_masks_16,
                        oracle_static_keys=oracle_keys,
                        oracle_cand_xy=cand_xy_g,
                        static_map_grid=None,
                        z_gpu=z_gpu,
                        greedy=False,
                        compute_logp=False,
                        amp_dtype=amp_dtype,
                    )
                    h_v5 = out_v5["h"]
                    at_v5 = out_v5["at_np"]
                    a1_v5 = out_v5["arg1_np"]
                    a2_v5 = out_v5["arg2_np"]

                    # Record V5 action telemetry when awake & active
                    act_aw = active & aw_v5_bool
                    if act_aw.any():
                        idxs = np.flatnonzero(act_aw)
                        for i in idxs:
                            a_i = int(at_v5[i])
                            v5_act_counts[i, a_i] += 1
                            if a_i == ACT_SELL:
                                v5_sells[i] += 1
                            elif a_i == ACT_UPGRADE_P1 and _slot_is_kind(o_v5_f32[i], int(a1_v5[i]), 1):
                                v5_upg_farm_p1[i] += 1

                    if v5_is_p0:
                        at0, a10, a20 = at_v5, a1_v5, a2_v5
                        at1, a11, a21 = at_dfa, a1_dfa, a2_dfa
                    else:
                        at0, a10, a20 = at_dfa, a1_dfa, a2_dfa
                        at1, a11, a21 = at_v5, a1_v5, a2_v5

                    env.step_v5_into_bf16(
                        at0, a10, a20,
                        at1, a11, a21,
                        obs0_np, tm0_np, pm0_np,
                        rew_np, done_np, rnd_np, win_np, aw0_np, dt0_np,
                        place_mode="oracle_ptr",
                        cand_bits_p0=cand0_np,
                        obs_p1=obs1_np,
                        type_mask_p1=tm1_np,
                        ptr_mask_p1=pm1_np,
                        cand_bits_p1=cand1_np,
                        awake_p1=aw1_np,
                        dt_p1=dt1_np,
                        map_ids=mids_np,
                    )

                    done_mask = done_np > 0.5
                    if done_mask.any():
                        just_done = done_mask & (~finished)
                        for i in np.flatnonzero(just_done):
                            finished[i] = True
                            wc = int(win_np[i])
                            v5_wc = wc if v5_is_p0 else -wc
                            sc = 1.0 if v5_wc > 0 else (0.0 if v5_wc < 0 else 0.5)
                            ac_row = v5_act_counts[i]
                            game_records.append({
                                "seed": int(cur_seed + i),
                                "v5_seat": v5_seat,
                                "v5_outcome": int(v5_wc),
                                "score": sc,
                                "round": int(rnd_np[i]),
                                "v5_max_farms": int(v5_max_farms[i]),
                                "v5_upg_farm_p1": int(v5_upg_farm_p1[i]),
                                "v5_sells": int(v5_sells[i]),
                                "dfa_max_farms": int(dfa_max_farms[i]),
                                "dfa_max_plant": int(dfa_max_plant[i]),
                                "dfa_max_repub": int(dfa_max_repub[i]),
                                "dfa_max_brf": int(dfa_max_brf[i]),
                                "dfa_upg_farm_p1": int(dfa_upg_farm_p1[i]),
                                "sends_grouped_rainbows": int(ac_row[IDX_SEND_GROUPED_RAINBOWS]),
                                "sends_grouped_zebras": int(ac_row[IDX_SEND_GROUPED_ZEBRAS]),
                                "sends_spaced_leads": int(ac_row[IDX_SEND_SPACED_LEADS]),
                                "sends_regrow_rainbows": int(ac_row[IDX_SEND_REGROW_RAINBOWS]),
                                "sends_camo_regrow_rainbows": int(ac_row[IDX_SEND_CAMO_REGROW_RAINBOWS]),
                                "sends_camo_leads": int(ac_row[IDX_SEND_CAMO_LEADS]),
                                "sends_fc_ceramic": int(ac_row[IDX_SEND_FC_CERAMIC]),
                                "sends_moab": int(ac_row[IDX_SEND_MOAB] + ac_row[IDX_SEND_FC_MOAB]),
                                "sends_bfb": int(ac_row[IDX_SEND_BFB] + ac_row[IDX_SEND_FC_BFB]),
                                "v5_bb": int(ac_row[ACT_BLOON_BOOST]),
                                "v5_tb": int(ac_row[ACT_TOWER_BOOST]),
                                "v5_spikes": int(ac_row[ACT_SPIKES_SENT_EXIT] + ac_row[ACT_SPIKES_AI_EXIT]),
                            })
                        h_v5[:, torch.from_numpy(done_mask).to(device), :] = 0.0

        # Summarize model vs DFAReferenceController
        n_comp = len(game_records)
        v5_w = sum(1 for r in game_records if r["v5_outcome"] > 0)
        draws = sum(1 for r in game_records if r["v5_outcome"] == 0)
        v5_l = sum(1 for r in game_records if r["v5_outcome"] < 0)
        boot_v5 = paired_bootstrap_ci(game_records, pair_key="seed", score_key="score", boot_seed=20261010 + m_idx)
        dfa_recs = [{**r, "score": 1.0 - r["score"]} for r in game_records]
        boot_dfa = paired_bootstrap_ci(dfa_recs, pair_key="seed", score_key="score", boot_seed=20261050 + m_idx)

        def _seat_stats(seat_id: int) -> Dict[str, Any]:
            sub = [r for r in game_records if r["v5_seat"] == seat_id]
            sw = sum(1 for r in sub if r["v5_outcome"] > 0)
            sd = sum(1 for r in sub if r["v5_outcome"] == 0)
            sl = sum(1 for r in sub if r["v5_outcome"] < 0)
            return {
                "wdl": f"{sw}-{sd}-{sl}",
                "v5_score_pct": round(100.0 * (sw + 0.5 * sd) / max(len(sub), 1), 2),
            }

        rnds = np.asarray([r["round"] for r in game_records], dtype=np.float64)
        loss_rnds = [r["round"] for r in game_records if r["v5_outcome"] < 0]
        win_rnds = [r["round"] for r in game_records if r["v5_outcome"] > 0]

        def _mean(key: str) -> float:
            return round(float(np.mean([r[key] for r in game_records])), 3)

        summ = {
            "model": name,
            "ckpt_path": str(TARGET_CKPTS[name]).replace("\\", "/"),
            "obs_dim": int(meta["obs_dim"]),
            "has_ep_locked_feature": bool(meta["has_ep_locked_feature"]),
            "n_games": int(n_comp),
            "v5_wins": int(v5_w),
            "draws": int(draws),
            "v5_losses": int(v5_l),
            "v5_wdl": f"{v5_w}-{draws}-{v5_l}",
            "v5_score_pct": boot_v5["mean_pct"],
            "v5_ci95_pct": [boot_v5["ci95_lo_pct"], boot_v5["ci95_hi_pct"]],
            "dfa_score_pct": boot_dfa["mean_pct"],
            "dfa_ci95_pct": [boot_dfa["ci95_lo_pct"], boot_dfa["ci95_hi_pct"]],
            "v5_p0": _seat_stats(0),
            "v5_p1": _seat_stats(1),
            "avg_round": round(float(rnds.mean()), 2),
            "median_round": round(float(np.median(rnds)), 1),
            "r18_pct": round(100.0 * float((rnds >= 18.0).mean()), 2),
            "r20_pct": round(100.0 * float((rnds >= 20.0).mean()), 2),
            "v5_farm_games_pct": round(100.0 * float(np.mean([r["v5_max_farms"] >= 1 for r in game_records])), 2),
            "v5_max_farms": _mean("v5_max_farms"),
            "v5_upg_farm_p1": _mean("v5_upg_farm_p1"),
            "dfa_max_farms": _mean("dfa_max_farms"),
            "dfa_max_plant": _mean("dfa_max_plant"),
            "dfa_max_repub": _mean("dfa_max_repub"),
            "dfa_max_brf": _mean("dfa_max_brf"),
            "dfa_upg_farm_p1": _mean("dfa_upg_farm_p1"),
            "v5_sells": _mean("v5_sells"),
            "v5_sends_grouped_rainbows": _mean("sends_grouped_rainbows"),
            "v5_sends_grouped_zebras": _mean("sends_grouped_zebras"),
            "v5_sends_spaced_leads": _mean("sends_spaced_leads"),
            "v5_sends_regrow_rainbows": _mean("sends_regrow_rainbows"),
            "v5_sends_camo_regrow_rainbows": _mean("sends_camo_regrow_rainbows"),
            "v5_sends_camo_leads": _mean("sends_camo_leads"),
            "v5_sends_fc_ceramic": _mean("sends_fc_ceramic"),
            "v5_sends_moab": _mean("sends_moab"),
            "v5_sends_bfb": _mean("sends_bfb"),
            "v5_bb": _mean("v5_bb"),
            "v5_tb": _mean("v5_tb"),
            "v5_spikes": _mean("v5_spikes"),
            "v5_loss_round_hist": {str(k): int(v) for k, v in sorted(collections.Counter(loss_rnds).items())},
            "v5_win_round_hist": {str(k): int(v) for k, v in sorted(collections.Counter(win_rnds).items())},
            "elapsed_s": round(time.perf_counter() - t_m, 2),
        }
        results[name] = summ
        _log(
            f"[A1] {name:18s} vs DFARef: {summ['v5_wdl']:10s} | V5={summ['v5_score_pct']:6.2f}% "
            f"[{summ['v5_ci95_pct'][0]:5.2f}, {summ['v5_ci95_pct'][1]:5.2f}] "
            f"(P0={summ['v5_p0']['v5_score_pct']:.1f}%, P1={summ['v5_p1']['v5_score_pct']:.1f}%) | "
            f"AvgR={summ['avg_round']:.2f} R18+={summ['r18_pct']:.1f}% R20+={summ['r20_pct']:.1f}% | "
            f"V5(MaxF={summ['v5_max_farms']:.2f} UpgFP1={summ['v5_upg_farm_p1']:.2f} Sell={summ['v5_sells']:.2f} "
            f"GRbw={summ['v5_sends_grouped_rainbows']:.2f} GZeb={summ['v5_sends_grouped_zebras']:.2f} "
            f"SLead={summ['v5_sends_spaced_leads']:.2f}) | "
            f"DFA(MaxF={summ['dfa_max_farms']:.2f} UpgFP1={summ['dfa_upg_farm_p1']:.2f}) ({summ['elapsed_s']:.1f}s)"
        )

    return {
        "n_seeds": n_seeds,
        "games_per_model": 2 * n_seeds,
        "seed_base": seed_base,
        "dfa_mode": "outscale",
        "dfa_close_round": 20,
        "models": results,
    }


# =============================================================================
# PART A2: 20-Game R11-R13 Kill-Forensics (exp_g4_self vs v5_psro_g4_s1)
# =============================================================================

@torch.no_grad()
def run_part_a2_kill_forensics(
    model_exp: Any,
    meta_exp: Dict[str, Any],
    model_s1: Any,
    meta_s1: Dict[str, Any],
    sim2real_mask: torch.Tensor,
    device: torch.device,
    amp_dtype: torch.dtype,
    n_seeds: int = 10,
    seed_base: int = 112001,
) -> Dict[str, Any]:
    _log(f"=== PART A2: {2*n_seeds}-Game Kill-Forensics (exp_g4_self vs v5_psro_g4_s1, Offside) ===")
    t0 = time.perf_counter()
    bit_masks_64 = tv5._make_bit_masks_64(device)
    bit_masks_24 = tv5._make_bit_masks_24(device)
    bit_masks_16 = tv5._make_bit_masks_16(device)

    probe_env = btdb_env.VecOffsideEnv(
        DATA_DIR, 1, FRAME_SKIP, MAX_TICKS, 0, 0.0, False, [OFFSIDE_MAP], 0, True, False, 1
    )
    cf_probe, cxy_probe = probe_env.v5_oracle_table(tv5.V5_ORACLE_K_DEFAULT)
    cand_feats_g = torch.from_numpy(cf_probe).to(device, dtype=amp_dtype)
    cand_xy_g = torch.from_numpy(cxy_probe).to(device, dtype=torch.float32)
    del probe_env

    ok_exp = model_exp.encode_oracle_static_keys(cand_feats_g)
    ok_s1 = model_s1.encode_oracle_static_keys(cand_feats_g)

    games: List[Dict[str, Any]] = []
    B = int(n_seeds)

    for exp_is_p0 in (True, False):
        m_p0, meta_p0, ok_p0, name_p0 = (
            (model_exp, meta_exp, ok_exp, "exp_g4_self")
            if exp_is_p0
            else (model_s1, meta_s1, ok_s1, "v5_psro_g4_s1")
        )
        m_p1, meta_p1, ok_p1, name_p1 = (
            (model_s1, meta_s1, ok_s1, "v5_psro_g4_s1")
            if exp_is_p0
            else (model_exp, meta_exp, ok_exp, "exp_g4_self")
        )

        env = btdb_env.VecOffsideEnv(
            DATA_DIR, B, FRAME_SKIP, MAX_TICKS, 0, 0.0, False, [OFFSIDE_MAP], 0, True, False, seed_base
        )
        if meta_p0.get("disable_reserve", False) and meta_p1.get("disable_reserve", False):
            env.set_disable_reserve(True)

        z0_gpu = (
            tv5.make_strategy_z_tensor(meta_p0["strategy_z"], B, int(getattr(m_p0, "z_dim", 0)), device, amp_dtype)
            if meta_p0.get("strategy_z")
            else None
        )
        z1_gpu = (
            tv5.make_strategy_z_tensor(meta_p1["strategy_z"], B, int(getattr(m_p1, "z_dim", 0)), device, amp_dtype)
            if meta_p1.get("strategy_z")
            else None
        )

        obs0_np = np.empty((B, tv5.V5_OBS_DIM), dtype=np.uint16)
        tm0_np = np.empty((B, tv5.V5_NUM_TYPES), dtype=np.bool_)
        pm0_np = np.empty((B, tv5.V5_NUM_PTR_TYPES), dtype=np.uint32)
        cand0_np = np.empty((B, 3, 2), dtype=np.uint64)

        obs1_np = np.empty((B, tv5.V5_OBS_DIM), dtype=np.uint16)
        tm1_np = np.empty((B, tv5.V5_NUM_TYPES), dtype=np.bool_)
        pm1_np = np.empty((B, tv5.V5_NUM_PTR_TYPES), dtype=np.uint32)
        cand1_np = np.empty((B, 3, 2), dtype=np.uint64)

        rew_np = np.empty((B,), dtype=np.float32)
        done_np = np.empty((B,), dtype=np.float32)
        rnd_np = np.empty((B,), dtype=np.int32)
        win_np = np.empty((B,), dtype=np.int32)
        aw0_np = np.ones((B,), dtype=np.uint8)
        dt0_np = np.ones((B,), dtype=np.uint8)
        aw1_np = np.ones((B,), dtype=np.uint8)
        dt1_np = np.ones((B,), dtype=np.uint8)
        mids_np = np.empty((B,), dtype=np.int64)

        env.reset_v5_into_bf16(
            obs0_np, tm0_np, pm0_np,
            place_mode="oracle_ptr",
            cand_bits_p0=cand0_np,
            obs_p1=obs1_np,
            type_mask_p1=tm1_np,
            ptr_mask_p1=pm1_np,
            cand_bits_p1=cand1_np,
            map_ids=mids_np,
        )
        aw0_np.fill(1)
        aw1_np.fill(1)
        h0 = m_p0.init_hidden(B, device, dtype=amp_dtype)
        h1 = m_p1.init_hidden(B, device, dtype=amp_dtype)
        finished = np.zeros(B, dtype=bool)

        # Action history & cumulative tower placed/sold per game per player (0, 1)
        act_logs: List[List[Tuple[float, int, int, str, int]]] = [[] for _ in range(B)]
        placed_cnt = [[collections.Counter(), collections.Counter()] for _ in range(B)]
        sold_cnt = [[0, 0] for _ in range(B)]
        prev_snap_bytes: List[Optional[bytes]] = [None] * B

        max_steps = (MAX_TICKS // FRAME_SKIP) + 16
        for step in range(max_steps):
            active = ~finished
            if not active.any():
                break

            # Capture exact pre-step snapshot bytes for active games (B=10 -> <1ms/step!)
            step_time_s = [0.0] * B
            step_round = [1] * B
            for i in np.flatnonzero(active):
                raw_b = env.snapshot_env_bytes(int(i))
                prev_snap_bytes[i] = raw_b
                # Cheaply read time_s and round from obs0_np (or snapshot on death)
                o_f = _bf16_u16_to_f32(obs0_np[i : i + 1])[0]
                step_round[i] = int(round(float(o_f[0]) * 40.0))
                step_time_s[i] = step * (FRAME_SKIP / 20.0)

            o0_priv = torch.from_numpy(obs0_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
            o1_priv = torch.from_numpy(obs1_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
            o0_act = tv5.apply_sim2real_obs_mask(o0_priv, sim2real_mask)
            o1_act = tv5.apply_sim2real_obs_mask(o1_priv, sim2real_mask)

            tm0_g = torch.from_numpy(tm0_np).to(device, non_blocking=True)
            tm1_g = torch.from_numpy(tm1_np).to(device, non_blocking=True)
            if meta_p0.get("disable_reserve", False):
                tm0_g[:, 18:24] = False
            if meta_p1.get("disable_reserve", False):
                tm1_g[:, 18:24] = False

            pm0_g = torch.from_numpy(pm0_np.view(np.int32)).to(device, non_blocking=True)
            pm1_g = torch.from_numpy(pm1_np.view(np.int32)).to(device, non_blocking=True)
            cb0_g = torch.from_numpy(cand0_np.view(np.int64)).to(device, non_blocking=True)
            cb1_g = torch.from_numpy(cand1_np.view(np.int64)).to(device, non_blocking=True)
            mi_g = torch.from_numpy(mids_np).to(device, non_blocking=True)
            aw0_bool = aw0_np > 0
            aw1_bool = aw1_np > 0
            aw0_g = torch.from_numpy(aw0_bool).to(device, non_blocking=True)
            aw1_g = torch.from_numpy(aw1_bool).to(device, non_blocking=True)

            out0 = tv5.act_v5_batch(
                model=m_p0, env=env, player_idx=0, env_indices_np=None,
                obs_actor_gpu=o0_act, obs_priv_gpu=None,
                tmask_gpu=tm0_g, pmask_gpu=pm0_g, place_bits_gpu=cb0_g, map_ids_gpu=mi_g,
                awake_mask_gpu=aw0_g, h=h0, hc=None,
                bit_masks_64=bit_masks_64, bit_masks_24=bit_masks_24, bit_masks_16=bit_masks_16,
                oracle_static_keys=ok_p0, oracle_cand_xy=cand_xy_g, static_map_grid=None,
                z_gpu=z0_gpu, greedy=False, compute_logp=False, amp_dtype=amp_dtype,
            )
            out1 = tv5.act_v5_batch(
                model=m_p1, env=env, player_idx=1, env_indices_np=None,
                obs_actor_gpu=o1_act, obs_priv_gpu=None,
                tmask_gpu=tm1_g, pmask_gpu=pm1_g, place_bits_gpu=cb1_g, map_ids_gpu=mi_g,
                awake_mask_gpu=aw1_g, h=h1, hc=None,
                bit_masks_64=bit_masks_64, bit_masks_24=bit_masks_24, bit_masks_16=bit_masks_16,
                oracle_static_keys=ok_p1, oracle_cand_xy=cand_xy_g, static_map_grid=None,
                z_gpu=z1_gpu, greedy=False, compute_logp=False, amp_dtype=amp_dtype,
            )
            h0, h1 = out0["h"], out1["h"]
            at0, a10, a20 = out0["at_np"], out0["arg1_np"], out0["arg2_np"]
            at1, a11, a21 = out1["at_np"], out1["arg1_np"], out1["arg2_np"]

            # Log non-wait actions for active games
            for i in np.flatnonzero(active):
                t_s = step_time_s[i]
                r_i = step_round[i]
                for p_idx, aw_b, at_arr, a1_arr in ((0, aw0_bool[i], at0, a10), (1, aw1_bool[i], at1, a11)):
                    if not aw_b:
                        continue
                    a_code = int(at_arr[i])
                    if a_code >= 3:
                        aname = V5_ACTION_NAMES[a_code]
                        act_logs[i].append((t_s, r_i, p_idx, aname, int(a1_arr[i])))
                        if a_code == 3:
                            placed_cnt[i][p_idx]["Dart"] += 1
                        elif a_code == 4:
                            placed_cnt[i][p_idx]["Farm"] += 1
                        elif a_code == 5:
                            placed_cnt[i][p_idx]["Ace"] += 1
                        elif a_code == ACT_SELL:
                            sold_cnt[i][p_idx] += 1

            env.step_v5_into_bf16(
                at0, a10, a20, at1, a11, a21,
                obs0_np, tm0_np, pm0_np,
                rew_np, done_np, rnd_np, win_np, aw0_np, dt0_np,
                place_mode="oracle_ptr",
                cand_bits_p0=cand0_np,
                obs_p1=obs1_np,
                type_mask_p1=tm1_np,
                ptr_mask_p1=pm1_np,
                cand_bits_p1=cand1_np,
                awake_p1=aw1_np,
                dt_p1=dt1_np,
                map_ids=mids_np,
            )

            done_mask = done_np > 0.5
            if done_mask.any():
                just_done = done_mask & (~finished)
                for i in np.flatnonzero(just_done):
                    finished[i] = True
                    wc = int(win_np[i])
                    r_end = int(rnd_np[i])
                    snap = _decode_snapshot_json(prev_snap_bytes[i])
                    death_tick = int(snap["tick"]) + FRAME_SKIP
                    death_time_s = round(float(snap["time_s"]) + (FRAME_SKIP / 20.0), 2)
                    t_last15_cut = step_time_s[i] - 15.0

                    if wc > 0:
                        win_p, lose_p = 0, 1
                        winner_name, loser_name = name_p0, name_p1
                    elif wc < 0:
                        win_p, lose_p = 1, 0
                        winner_name, loser_name = name_p1, name_p0
                    else:
                        win_p, lose_p = -1, -1
                        winner_name, loser_name = "DRAW", "DRAW"

                    lp = snap["players"][lose_p] if lose_p >= 0 else snap["players"][0]
                    wp = snap["players"][win_p] if win_p >= 0 else snap["players"][1]

                    # Summarize loser's remaining towers at death
                    loser_towers = [
                        f"{tw['kind'].replace('Monkey', '').replace('Banana', '')}({tw['path1']}-{tw['path2']})"
                        for tw in lp["towers"]
                    ]
                    winner_towers = [
                        f"{tw['kind'].replace('Monkey', '').replace('Banana', '')}({tw['path1']}-{tw['path2']})"
                        for tw in wp["towers"]
                    ]

                    # Summarize active bloons on loser's track (sorted by dist descending = closest to exit!)
                    bloons = lp["bloons"]
                    bloons_sorted = sorted(bloons, key=lambda bl: -float(bl["dist"]))
                    sent_bloons = [bl for bl in bloons_sorted if bl["is_sent"]]
                    ai_bloons = [bl for bl in bloons_sorted if not bl["is_sent"]]

                    def _bloon_tag(bl: Dict[str, Any]) -> str:
                        p = ""
                        if bl.get("camo"):
                            p += "Camo"
                        if bl.get("regrow"):
                            p += "Regrow"
                        if bl.get("boosted"):
                            p += "Boosted"
                        src = "Sent" if bl.get("is_sent") else "AI"
                        return f"{src}:{p}{bl['kind']}"

                    front_bloons = bloons_sorted[:25]
                    front_counts = collections.Counter(_bloon_tag(bl) for bl in front_bloons)
                    sent_kind_counts = collections.Counter(_bloon_tag(bl) for bl in sent_bloons)
                    killing_bloon_tag = _bloon_tag(bloons_sorted[0]) if bloons_sorted else "None"
                    max_dist = round(float(bloons_sorted[0]["dist"]), 1) if bloons_sorted else 0.0

                    # Actions in last 15 seconds
                    win_sends_15s: collections.Counter = collections.Counter()
                    win_sells_15s = 0
                    win_bb_15s = 0
                    lose_tb_15s = 0
                    lose_spikes_15s = 0
                    lose_sells_15s = 0
                    for (t_a, _r_a, p_a, aname, _arg) in act_logs[i]:
                        if t_a < t_last15_cut:
                            continue
                        if p_a == win_p:
                            if aname.startswith("Send"):
                                win_sends_15s[aname.replace("Send", "")] += 1
                            elif aname == "Sell":
                                win_sells_15s += 1
                            elif aname == "BloonBoost":
                                win_bb_15s += 1
                        elif p_a == lose_p:
                            if aname == "TowerBoost":
                                lose_tb_15s += 1
                            elif aname.startswith("PlaceSpikes"):
                                lose_spikes_15s += 1
                            elif aname == "Sell":
                                lose_sells_15s += 1

                    games.append({
                        "seed": int(seed_base + i),
                        "p0": name_p0,
                        "p1": name_p1,
                        "winner": winner_name,
                        "loser": loser_name,
                        "death_round": r_end,
                        "death_tick": death_tick,
                        "death_time_s": death_time_s,
                        "loser_lives_pre_death": int(lp["lives"]),
                        "loser_cash": round(float(lp["cash"]), 1),
                        "loser_eco": round(float(lp["eco"]), 1),
                        "loser_unused_tb": int(lp["tower_boosts_left"]),
                        "loser_unused_spikes": int(lp["spikes_left"]),
                        "loser_tb_active_s": round(float(lp["tower_boost_active_s"]), 2),
                        "loser_towers_placed": dict(placed_cnt[i][lose_p]) if lose_p >= 0 else {},
                        "loser_towers_sold": int(sold_cnt[i][lose_p]) if lose_p >= 0 else 0,
                        "loser_towers_remaining_count": len(loser_towers),
                        "loser_towers_remaining": loser_towers,
                        "loser_last15s": {"tb": lose_tb_15s, "spikes": lose_spikes_15s, "sells": lose_sells_15s},
                        "winner_cash": round(float(wp["cash"]), 1),
                        "winner_eco": round(float(wp["eco"]), 1),
                        "winner_towers_sold_total": int(sold_cnt[i][win_p]) if win_p >= 0 else 0,
                        "winner_towers_sold_last15s": int(win_sells_15s),
                        "winner_towers_remaining_count": len(winner_towers),
                        "winner_towers_remaining": winner_towers,
                        "winner_bb_last15s": int(win_bb_15s),
                        "winner_sends_last15s": dict(win_sends_15s.most_common()),
                        "loser_active_sent_bloons": len(sent_bloons),
                        "loser_active_ai_bloons": len(ai_bloons),
                        "front_bloon_dist": max_dist,
                        "killing_bloon_front": killing_bloon_tag,
                        "front25_bloons": dict(front_counts.most_common(6)),
                        "all_sent_bloons_on_track": dict(sent_kind_counts.most_common(6)),
                    })

                d_gpu = torch.from_numpy(done_mask).to(device)
                h0[:, d_gpu, :] = 0.0
                h1[:, d_gpu, :] = 0.0

    # Aggregate forensics summary
    exp_wins = sum(1 for g in games if g["winner"] == "exp_g4_self")
    s1_wins = sum(1 for g in games if g["winner"] == "v5_psro_g4_s1")
    draws = sum(1 for g in games if g["winner"] == "DRAW")
    rnd_hist = dict(sorted(collections.Counter(g["death_round"] for g in games).items()))
    kill_bloon_hist = dict(collections.Counter(g["killing_bloon_front"] for g in games).most_common())
    agg_sends_15s: collections.Counter = collections.Counter()
    for g in games:
        for k, v in g["winner_sends_last15s"].items():
            agg_sends_15s[k] += v

    def _by_winner_stats(wname: str) -> Dict[str, Any]:
        sub = [g for g in games if g["winner"] == wname]
        if not sub:
            return {"count": 0}
        s15: collections.Counter = collections.Counter()
        for g in sub:
            for k, v in g["winner_sends_last15s"].items():
                s15[k] += v
        return {
            "count": len(sub),
            "avg_death_round": round(float(np.mean([g["death_round"] for g in sub])), 2),
            "avg_death_time_s": round(float(np.mean([g["death_time_s"] for g in sub])), 1),
            "winner_sold_pct": round(100.0 * float(np.mean([g["winner_towers_sold_last15s"] > 0 for g in sub])), 1),
            "winner_avg_sells_last15s": round(float(np.mean([g["winner_towers_sold_last15s"] for g in sub])), 2),
            "winner_bb_15s_pct": round(100.0 * float(np.mean([g["winner_bb_last15s"] > 0 for g in sub])), 1),
            "loser_avg_cash": round(float(np.mean([g["loser_cash"] for g in sub])), 1),
            "loser_avg_eco": round(float(np.mean([g["loser_eco"] for g in sub])), 1),
            "loser_avg_unused_tb": round(float(np.mean([g["loser_unused_tb"] for g in sub])), 2),
            "loser_avg_unused_spikes": round(float(np.mean([g["loser_unused_spikes"] for g in sub])), 2),
            "loser_avg_towers_rem": round(float(np.mean([g["loser_towers_remaining_count"] for g in sub])), 2),
            "top_winner_sends_15s_per_game": [[k, round(v / len(sub), 2)] for k, v in s15.most_common(8)],
        }

    summary = {
        "n_games": len(games),
        "exp_g4_self_wins": exp_wins,
        "v5_psro_g4_s1_wins": s1_wins,
        "draws": draws,
        "death_round_hist": {str(k): int(v) for k, v in rnd_hist.items()},
        "avg_death_round": round(float(np.mean([g["death_round"] for g in games])), 2),
        "avg_death_time_s": round(float(np.mean([g["death_time_s"] for g in games])), 1),
        "loser_avg_cash": round(float(np.mean([g["loser_cash"] for g in games])), 1),
        "loser_avg_eco": round(float(np.mean([g["loser_eco"] for g in games])), 1),
        "loser_avg_unused_tb": round(float(np.mean([g["loser_unused_tb"] for g in games])), 2),
        "loser_avg_unused_spikes": round(float(np.mean([g["loser_unused_spikes"] for g in games])), 2),
        "loser_unused_tb_gt0_pct": round(100.0 * float(np.mean([g["loser_unused_tb"] > 0 for g in games])), 1),
        "loser_unused_spikes_gt0_pct": round(100.0 * float(np.mean([g["loser_unused_spikes"] > 0 for g in games])), 1),
        "loser_avg_towers_remaining": round(float(np.mean([g["loser_towers_remaining_count"] for g in games])), 2),
        "loser_avg_towers_sold": round(float(np.mean([g["loser_towers_sold"] for g in games])), 2),
        "winner_avg_sells_total": round(float(np.mean([g["winner_towers_sold_total"] for g in games])), 2),
        "winner_avg_sells_last15s": round(float(np.mean([g["winner_towers_sold_last15s"] for g in games])), 2),
        "winner_sold_in_last15s_pct": round(100.0 * float(np.mean([g["winner_towers_sold_last15s"] > 0 for g in games])), 1),
        "winner_bb_in_last15s_pct": round(100.0 * float(np.mean([g["winner_bb_last15s"] > 0 for g in games])), 1),
        "killing_bloon_front_hist": kill_bloon_hist,
        "top_winner_sends_15s_per_game": [[k, round(v / max(len(games), 1), 2)] for k, v in agg_sends_15s.most_common(10)],
        "by_winner": {
            "exp_g4_self": _by_winner_stats("exp_g4_self"),
            "v5_psro_g4_s1": _by_winner_stats("v5_psro_g4_s1"),
        },
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    _log(
        f"[A2] Done in {summary['elapsed_s']:.1f}s: exp_g4_self {exp_wins}-{draws}-{s1_wins} v5_psro_g4_s1 | "
        f"AvgDeathR={summary['avg_death_round']:.2f} ({summary['avg_death_time_s']:.1f}s) | "
        f"Loser unused TB={summary['loser_avg_unused_tb']:.2f}, Spikes={summary['loser_avg_unused_spikes']:.2f}, "
        f"Cash=${summary['loser_avg_cash']:.0f}, Eco={summary['loser_avg_eco']:.0f} | "
        f"WinnerSell15s={summary['winner_sold_in_last15s_pct']:.0f}%"
    )
    return {"summary": summary, "games": games}


# =============================================================================
# PART A3: V5-vs-V5 R16-R28 Held-Out Fork H2H (400 mirrored games each)
# =============================================================================

def _select_stratified_fork_snaps(archive_path: str, n_snaps: int = 200) -> Tuple[List[Any], List[Dict[str, Any]]]:
    snaps, hdr = load_fork_archive(archive_path, expected_sim_hash=None)
    records_meta = hdr.get("records_meta", [])
    strata_defs = [("R16-18", 16, 18), ("R19-21", 19, 21), ("R22-24", 22, 24), ("R25-28", 25, 28)]
    per_stratum = n_snaps // len(strata_defs)

    selected_snaps: List[Any] = []
    selected_meta: List[Dict[str, Any]] = []
    for s_name, r_lo, r_hi in strata_defs:
        # Prefer unique base states (swapped_twin == False) since we mirror both seats explicitly
        base_idxs = [
            i for i, sn in enumerate(snaps)
            if r_lo <= int(sn.round) <= r_hi
            and (i >= len(records_meta) or not records_meta[i].get("swapped_twin", False))
        ]
        if len(base_idxs) < per_stratum:
            extra = [
                i for i, sn in enumerate(snaps)
                if r_lo <= int(sn.round) <= r_hi and i not in set(base_idxs)
            ]
            base_idxs.extend(extra)
        # Evenly spaced deterministic sample
        step = len(base_idxs) / float(per_stratum)
        chosen = [base_idxs[int(k * step)] for k in range(per_stratum)]
        for idx in chosen:
            selected_snaps.append(snaps[idx])
            selected_meta.append({
                "archive_idx": int(idx),
                "round": int(snaps[idx].round),
                "stratum": s_name,
            })
    return selected_snaps, selected_meta


@torch.no_grad()
def run_part_a3_fork_h2h(
    models: Dict[str, Any],
    metas: Dict[str, Dict[str, Any]],
    sim2real_mask: torch.Tensor,
    device: torch.device,
    amp_dtype: torch.dtype,
    n_snaps: int = 200,
    batch_size: int = 100,
    seed_base: int = 113001,
) -> Dict[str, Any]:
    _log(f"=== PART A3: V5-vs-V5 R16-R28 Held-Out Fork H2H ({n_snaps} snaps x 2 seats = {2*n_snaps} games/pair) ===")
    snaps, snap_meta = _select_stratified_fork_snaps(FORK_EVAL_ARCHIVE, n_snaps=n_snaps)
    bit_masks_64 = tv5._make_bit_masks_64(device)
    bit_masks_24 = tv5._make_bit_masks_24(device)
    bit_masks_16 = tv5._make_bit_masks_16(device)

    probe_env = btdb_env.VecOffsideEnv(
        DATA_DIR, 1, FRAME_SKIP, MAX_TICKS, 0, 0.0, False, [OFFSIDE_MAP], 0, True, False, 1
    )
    cf_probe, cxy_probe = probe_env.v5_oracle_table(tv5.V5_ORACLE_K_DEFAULT)
    cand_feats_g = torch.from_numpy(cf_probe).to(device, dtype=amp_dtype)
    cand_xy_g = torch.from_numpy(cxy_probe).to(device, dtype=torch.float32)
    del probe_env

    pairs = [
        ("v5_randlock_anchor", "v5_psro_g4_s1"),
        ("v5_randlock_anchor", "exp_g4_self"),
    ]
    out_pairs: Dict[str, Any] = {}

    for p_idx, (name_a, name_b) in enumerate(pairs):
        t_p = time.perf_counter()
        m_a, meta_a = models[name_a], metas[name_a]
        m_b, meta_b = models[name_b], metas[name_b]
        ok_a = m_a.encode_oracle_static_keys(cand_feats_g)
        ok_b = m_b.encode_oracle_static_keys(cand_feats_g)

        game_records: List[Dict[str, Any]] = []

        for a_is_p0 in (True, False):
            m_p0, meta_p0, ok_p0 = (m_a, meta_a, ok_a) if a_is_p0 else (m_b, meta_b, ok_b)
            m_p1, meta_p1, ok_p1 = (m_b, meta_b, ok_b) if a_is_p0 else (m_a, meta_a, ok_a)
            a_seat = 0 if a_is_p0 else 1

            for off in range(0, len(snaps), batch_size):
                chunk = snaps[off : off + batch_size]
                B = len(chunk)
                env = btdb_env.VecOffsideEnv(
                    DATA_DIR, B, FRAME_SKIP, MAX_TICKS, 0, 0.0, False, [OFFSIDE_MAP], 0, True, False,
                    seed_base + p_idx * 10000 + off,
                )
                if meta_p0.get("disable_reserve", False) and meta_p1.get("disable_reserve", False):
                    env.set_disable_reserve(True)

                z0_gpu = (
                    tv5.make_strategy_z_tensor(meta_p0["strategy_z"], B, int(getattr(m_p0, "z_dim", 0)), device, amp_dtype)
                    if meta_p0.get("strategy_z")
                    else None
                )
                z1_gpu = (
                    tv5.make_strategy_z_tensor(meta_p1["strategy_z"], B, int(getattr(m_p1, "z_dim", 0)), device, amp_dtype)
                    if meta_p1.get("strategy_z")
                    else None
                )

                obs0_np = np.empty((B, tv5.V5_OBS_DIM), dtype=np.uint16)
                tm0_np = np.empty((B, tv5.V5_NUM_TYPES), dtype=np.bool_)
                pm0_np = np.empty((B, tv5.V5_NUM_PTR_TYPES), dtype=np.uint32)
                cand0_np = np.empty((B, 3, 2), dtype=np.uint64)

                obs1_np = np.empty((B, tv5.V5_OBS_DIM), dtype=np.uint16)
                tm1_np = np.empty((B, tv5.V5_NUM_TYPES), dtype=np.bool_)
                pm1_np = np.empty((B, tv5.V5_NUM_PTR_TYPES), dtype=np.uint32)
                cand1_np = np.empty((B, 3, 2), dtype=np.uint64)

                rew_np = np.empty((B,), dtype=np.float32)
                done_np = np.empty((B,), dtype=np.float32)
                rnd_np = np.empty((B,), dtype=np.int32)
                win_np = np.empty((B,), dtype=np.int32)
                aw0_np = np.ones((B,), dtype=np.uint8)
                dt0_np = np.ones((B,), dtype=np.uint8)
                aw1_np = np.ones((B,), dtype=np.uint8)
                dt1_np = np.ones((B,), dtype=np.uint8)
                mids_np = np.empty((B,), dtype=np.int64)

                env.reset_v5_into_bf16(
                    obs0_np, tm0_np, pm0_np,
                    place_mode="oracle_ptr",
                    cand_bits_p0=cand0_np,
                    obs_p1=obs1_np,
                    type_mask_p1=tm1_np,
                    ptr_mask_p1=pm1_np,
                    cand_bits_p1=cand1_np,
                    map_ids=mids_np,
                )
                for i, sn in enumerate(chunk):
                    env.restore_env(i, sn)

                # Populate restored V5 obs/masks with 1 Wait1 step (0.3s)
                z_noop = np.zeros((B,), dtype=np.int64)
                env.step_v5_into_bf16(
                    z_noop, z_noop, z_noop, z_noop, z_noop, z_noop,
                    obs0_np, tm0_np, pm0_np,
                    rew_np, done_np, rnd_np, win_np, aw0_np, dt0_np,
                    place_mode="oracle_ptr",
                    cand_bits_p0=cand0_np,
                    obs_p1=obs1_np,
                    type_mask_p1=tm1_np,
                    ptr_mask_p1=pm1_np,
                    cand_bits_p1=cand1_np,
                    awake_p1=aw1_np,
                    dt_p1=dt1_np,
                    map_ids=mids_np,
                )

                h0 = m_p0.init_hidden(B, device, dtype=amp_dtype)
                h1 = m_p1.init_hidden(B, device, dtype=amp_dtype)
                finished = done_np > 0.5

                smfc_p0 = np.zeros(B, dtype=np.int32)
                gz_p0 = np.zeros(B, dtype=np.int32)
                smfc_p1 = np.zeros(B, dtype=np.int32)
                gz_p1 = np.zeros(B, dtype=np.int32)
                sells_p0 = np.zeros(B, dtype=np.int32)
                sells_p1 = np.zeros(B, dtype=np.int32)

                for i in np.flatnonzero(finished):
                    wc = int(win_np[i])
                    a_wc = wc if a_is_p0 else -wc
                    game_records.append({
                        "snap_idx": int(off + i),
                        "start_round": int(chunk[i].round),
                        "a_seat": a_seat,
                        "a_outcome": int(a_wc),
                        "score": 1.0 if a_wc > 0 else (0.0 if a_wc < 0 else 0.5),
                        "end_round": int(rnd_np[i]),
                        "a_smfc": 0, "a_gz": 0, "a_sells": 0,
                        "b_smfc": 0, "b_gz": 0, "b_sells": 0,
                    })

                max_steps = (MAX_TICKS // FRAME_SKIP) + 16
                for _ in range(max_steps):
                    active = ~finished
                    if not active.any():
                        break

                    o0_f32 = _bf16_u16_to_f32(obs0_np)
                    o1_f32 = _bf16_u16_to_f32(obs1_np)

                    o0_priv = torch.from_numpy(obs0_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
                    o1_priv = torch.from_numpy(obs1_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
                    o0_act = tv5.apply_sim2real_obs_mask(o0_priv, sim2real_mask)
                    o1_act = tv5.apply_sim2real_obs_mask(o1_priv, sim2real_mask)

                    tm0_g = torch.from_numpy(tm0_np).to(device, non_blocking=True)
                    tm1_g = torch.from_numpy(tm1_np).to(device, non_blocking=True)
                    if meta_p0.get("disable_reserve", False):
                        tm0_g[:, 18:24] = False
                    if meta_p1.get("disable_reserve", False):
                        tm1_g[:, 18:24] = False
                    pm0_g = torch.from_numpy(pm0_np.view(np.int32)).to(device, non_blocking=True)
                    pm1_g = torch.from_numpy(pm1_np.view(np.int32)).to(device, non_blocking=True)
                    cb0_g = torch.from_numpy(cand0_np.view(np.int64)).to(device, non_blocking=True)
                    cb1_g = torch.from_numpy(cand1_np.view(np.int64)).to(device, non_blocking=True)
                    mi_g = torch.from_numpy(mids_np).to(device, non_blocking=True)
                    aw0_bool = aw0_np > 0
                    aw1_bool = aw1_np > 0
                    aw0_g = torch.from_numpy(aw0_bool).to(device, non_blocking=True)
                    aw1_g = torch.from_numpy(aw1_bool).to(device, non_blocking=True)

                    out0 = tv5.act_v5_batch(
                        model=m_p0, env=env, player_idx=0, env_indices_np=None,
                        obs_actor_gpu=o0_act, obs_priv_gpu=None,
                        tmask_gpu=tm0_g, pmask_gpu=pm0_g, place_bits_gpu=cb0_g, map_ids_gpu=mi_g,
                        awake_mask_gpu=aw0_g, h=h0, hc=None,
                        bit_masks_64=bit_masks_64, bit_masks_24=bit_masks_24, bit_masks_16=bit_masks_16,
                        oracle_static_keys=ok_p0, oracle_cand_xy=cand_xy_g, static_map_grid=None,
                        z_gpu=z0_gpu, greedy=False, compute_logp=False, amp_dtype=amp_dtype,
                    )
                    out1 = tv5.act_v5_batch(
                        model=m_p1, env=env, player_idx=1, env_indices_np=None,
                        obs_actor_gpu=o1_act, obs_priv_gpu=None,
                        tmask_gpu=tm1_g, pmask_gpu=pm1_g, place_bits_gpu=cb1_g, map_ids_gpu=mi_g,
                        awake_mask_gpu=aw1_g, h=h1, hc=None,
                        bit_masks_64=bit_masks_64, bit_masks_24=bit_masks_24, bit_masks_16=bit_masks_16,
                        oracle_static_keys=ok_p1, oracle_cand_xy=cand_xy_g, static_map_grid=None,
                        z_gpu=z1_gpu, greedy=False, compute_logp=False, amp_dtype=amp_dtype,
                    )
                    h0, h1 = out0["h"], out1["h"]
                    at0, a10, a20 = out0["at_np"], out0["arg1_np"], out0["arg2_np"]
                    at1, a11, a21 = out1["at_np"], out1["arg1_np"], out1["arg2_np"]

                    # Track SMFC (Dart ability) and GZ (Ace ability) activations
                    for i in np.flatnonzero(active & aw0_bool):
                        if at0[i] == ACT_ABILITY:
                            slot = int(a10[i])
                            if _slot_is_kind(o0_f32[i], slot, 0):
                                smfc_p0[i] += 1
                            elif _slot_is_kind(o0_f32[i], slot, 2):
                                gz_p0[i] += 1
                        elif at0[i] == ACT_SELL:
                            sells_p0[i] += 1
                    for i in np.flatnonzero(active & aw1_bool):
                        if at1[i] == ACT_ABILITY:
                            slot = int(a11[i])
                            if _slot_is_kind(o1_f32[i], slot, 0):
                                smfc_p1[i] += 1
                            elif _slot_is_kind(o1_f32[i], slot, 2):
                                gz_p1[i] += 1
                        elif at1[i] == ACT_SELL:
                            sells_p1[i] += 1

                    env.step_v5_into_bf16(
                        at0, a10, a20, at1, a11, a21,
                        obs0_np, tm0_np, pm0_np,
                        rew_np, done_np, rnd_np, win_np, aw0_np, dt0_np,
                        place_mode="oracle_ptr",
                        cand_bits_p0=cand0_np,
                        obs_p1=obs1_np,
                        type_mask_p1=tm1_np,
                        ptr_mask_p1=pm1_np,
                        cand_bits_p1=cand1_np,
                        awake_p1=aw1_np,
                        dt_p1=dt1_np,
                        map_ids=mids_np,
                    )

                    done_mask = done_np > 0.5
                    if done_mask.any():
                        just_done = done_mask & (~finished)
                        for i in np.flatnonzero(just_done):
                            finished[i] = True
                            wc = int(win_np[i])
                            a_wc = wc if a_is_p0 else -wc
                            game_records.append({
                                "snap_idx": int(off + i),
                                "start_round": int(chunk[i].round),
                                "a_seat": a_seat,
                                "a_outcome": int(a_wc),
                                "score": 1.0 if a_wc > 0 else (0.0 if a_wc < 0 else 0.5),
                                "end_round": int(rnd_np[i]),
                                "a_smfc": int(smfc_p0[i] if a_is_p0 else smfc_p1[i]),
                                "a_gz": int(gz_p0[i] if a_is_p0 else gz_p1[i]),
                                "a_sells": int(sells_p0[i] if a_is_p0 else sells_p1[i]),
                                "b_smfc": int(smfc_p1[i] if a_is_p0 else smfc_p0[i]),
                                "b_gz": int(gz_p1[i] if a_is_p0 else gz_p0[i]),
                                "b_sells": int(sells_p1[i] if a_is_p0 else sells_p0[i]),
                            })
                        d_gpu = torch.from_numpy(done_mask).to(device)
                        h0[:, d_gpu, :] = 0.0
                        h1[:, d_gpu, :] = 0.0

        a_w = sum(1 for r in game_records if r["a_outcome"] > 0)
        draws = sum(1 for r in game_records if r["a_outcome"] == 0)
        b_w = sum(1 for r in game_records if r["a_outcome"] < 0)
        boot = paired_bootstrap_ci(game_records, pair_key="snap_idx", score_key="score", boot_seed=20261300 + p_idx)
        end_r = np.asarray([r["end_round"] for r in game_records], dtype=np.float64)

        def _seat(s_id: int) -> Dict[str, Any]:
            sub = [r for r in game_records if r["a_seat"] == s_id]
            sw = sum(1 for r in sub if r["a_outcome"] > 0)
            sd = sum(1 for r in sub if r["a_outcome"] == 0)
            sl = sum(1 for r in sub if r["a_outcome"] < 0)
            return {"wdl": f"{sw}-{sd}-{sl}", "score_pct": round(100.0 * (sw + 0.5 * sd) / max(len(sub), 1), 2)}

        pair_key = f"{name_a}_vs_{name_b}"
        summ = {
            "a": name_a,
            "b": name_b,
            "n_games": len(game_records),
            "a_wins": int(a_w),
            "draws": int(draws),
            "b_wins": int(b_w),
            "wdl": f"{a_w}-{draws}-{b_w}",
            "a_score_pct": boot["mean_pct"],
            "a_ci95_pct": [boot["ci95_lo_pct"], boot["ci95_hi_pct"]],
            "a_p0": _seat(0),
            "a_p1": _seat(1),
            "avg_round": round(float(end_r.mean()), 2),
            "median_round": round(float(np.median(end_r)), 1),
            "r20_pct": round(100.0 * float((end_r >= 20.0).mean()), 2),
            "r25_pct": round(100.0 * float((end_r >= 25.0).mean()), 2),
            "a_smfc_per_game": round(float(np.mean([r["a_smfc"] for r in game_records])), 3),
            "a_smfc_games_pct": round(100.0 * float(np.mean([r["a_smfc"] > 0 for r in game_records])), 1),
            "a_gz_per_game": round(float(np.mean([r["a_gz"] for r in game_records])), 3),
            "a_gz_games_pct": round(100.0 * float(np.mean([r["a_gz"] > 0 for r in game_records])), 1),
            "a_sells_per_game": round(float(np.mean([r["a_sells"] for r in game_records])), 2),
            "b_smfc_per_game": round(float(np.mean([r["b_smfc"] for r in game_records])), 3),
            "b_smfc_games_pct": round(100.0 * float(np.mean([r["b_smfc"] > 0 for r in game_records])), 1),
            "b_gz_per_game": round(float(np.mean([r["b_gz"] for r in game_records])), 3),
            "b_gz_games_pct": round(100.0 * float(np.mean([r["b_gz"] > 0 for r in game_records])), 1),
            "b_sells_per_game": round(float(np.mean([r["b_sells"] for r in game_records])), 2),
            "elapsed_s": round(time.perf_counter() - t_p, 2),
        }
        out_pairs[pair_key] = summ
        _log(
            f"[A3] {name_a} vs {name_b}: {summ['wdl']} | {summ['a_score_pct']:.2f}% "
            f"[{summ['a_ci95_pct'][0]:.2f}, {summ['a_ci95_pct'][1]:.2f}] | "
            f"AvgR={summ['avg_round']:.2f} R20+={summ['r20_pct']:.1f}% R25+={summ['r25_pct']:.1f}% | "
            f"A(SMFC={summ['a_smfc_per_game']:.2f} GZ={summ['a_gz_per_game']:.2f}) "
            f"B(SMFC={summ['b_smfc_per_game']:.2f} GZ={summ['b_gz_per_game']:.2f}) ({summ['elapsed_s']:.1f}s)"
        )

    return {
        "archive": FORK_EVAL_ARCHIVE,
        "n_snaps": len(snaps),
        "games_per_pair": 2 * len(snaps),
        "stratum_counts": dict(collections.Counter(m["stratum"] for m in snap_meta)),
        "pairs": out_pairs,
    }


# =============================================================================
# PART A4: Zero-Shot 10-Map Stress Eval (50 games/map x 10 maps x 2 bots x 2 models)
# =============================================================================

@torch.no_grad()
def run_part_a4_multimap_stress(
    models: Dict[str, Any],
    metas: Dict[str, Dict[str, Any]],
    sim2real_mask: torch.Tensor,
    device: torch.device,
    amp_dtype: torch.dtype,
    games_per_map: int = 50,
    seed_base: int = 114001,
) -> Dict[str, Any]:
    n_maps = len(STRESS_MAPS)
    B = int(games_per_map)
    bots = [("Grandmaster", 21), ("ProFarm", 5)]
    eval_models = ["v5_psro_g4_s1", "v5_randlock_anchor"]

    _log(
        f"=== PART A4: Zero-Shot {n_maps}-Map Stress Eval "
        f"({games_per_map} games/map x {n_maps} maps = {games_per_map * n_maps} games/bot/model) ==="
    )

    bit_masks_64 = tv5._make_bit_masks_64(device)
    bit_masks_24 = tv5._make_bit_masks_24(device)
    bit_masks_16 = tv5._make_bit_masks_16(device)

    results_by_model: Dict[str, Dict[str, Any]] = {
        mn: {"bots": {}} for mn in eval_models
    }

    for b_idx, (bot_name, bot_mode) in enumerate(bots):
        t_bot = time.perf_counter()
        per_map_by_model: Dict[str, Dict[str, Any]] = {mn: {} for mn in eval_models}
        ood_acc: Dict[str, List[Any]] = {mn: [0, 0, 0, []] for mn in eval_models}  # w, d, l, rnds

        for m_idx, minfo in enumerate(STRESS_MAPS):
            slug = minfo["slug"]
            mpath = minfo["path"]
            map_seed = seed_base + b_idx * 10000 + m_idx * 100

            env = btdb_env.VecOffsideEnv(
                DATA_DIR, B, FRAME_SKIP, MAX_TICKS, bot_mode, 0.0, False, [mpath], 0, True, False, map_seed
            )
            env.set_disable_reserve(True)
            cf_np, cxy_np = env.v5_oracle_table(tv5.V5_ORACLE_K_DEFAULT)
            cand_feats_g = torch.from_numpy(cf_np).to(device, dtype=amp_dtype)
            cand_xy_g = torch.from_numpy(cxy_np).to(device, dtype=torch.float32)

            obs_np = np.empty((B, tv5.V5_OBS_DIM), dtype=np.uint16)
            tm_np = np.empty((B, tv5.V5_NUM_TYPES), dtype=np.bool_)
            pm_np = np.empty((B, tv5.V5_NUM_PTR_TYPES), dtype=np.uint32)
            cand_np = np.empty((B, 3, 2), dtype=np.uint64)
            rew_np = np.empty((B,), dtype=np.float32)
            done_np = np.empty((B,), dtype=np.float32)
            rnd_np = np.empty((B,), dtype=np.int32)
            win_np = np.empty((B,), dtype=np.int32)
            aw_np = np.ones((B,), dtype=np.uint8)
            dt_np = np.ones((B,), dtype=np.uint8)
            mids_np = np.empty((B,), dtype=np.int64)

            for m_name in eval_models:
                model = models[m_name]
                meta = metas[m_name]
                oracle_keys = model.encode_oracle_static_keys(cand_feats_g)
                z_gpu = (
                    tv5.make_strategy_z_tensor(meta["strategy_z"], B, int(getattr(model, "z_dim", 0)), device, amp_dtype)
                    if meta.get("strategy_z")
                    else None
                )

                env.set_seed(map_seed)
                env.reset_v5_into_bf16(
                    obs_np, tm_np, pm_np,
                    place_mode="oracle_ptr",
                    cand_bits_p0=cand_np,
                    map_ids=mids_np,
                )
                aw_np.fill(1)
                h = model.init_hidden(B, device, dtype=amp_dtype)
                finished = np.zeros(B, dtype=bool)
                outcomes = np.zeros(B, dtype=np.int32)
                end_rounds = np.zeros(B, dtype=np.int32)

                max_steps = (MAX_TICKS // FRAME_SKIP) + 16
                for _ in range(max_steps):
                    if finished.all():
                        break
                    o_priv = torch.from_numpy(obs_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
                    o_act = tv5.apply_sim2real_obs_mask(o_priv, sim2real_mask)
                    tm_g = torch.from_numpy(tm_np).to(device, non_blocking=True)
                    if meta.get("disable_reserve", False):
                        tm_g[:, 18:24] = False
                    pm_g = torch.from_numpy(pm_np.view(np.int32)).to(device, non_blocking=True)
                    cb_g = torch.from_numpy(cand_np.view(np.int64)).to(device, non_blocking=True)
                    mi_g = torch.from_numpy(mids_np).to(device, non_blocking=True)
                    aw_g = torch.from_numpy(aw_np > 0).to(device, non_blocking=True)

                    out = tv5.act_v5_batch(
                        model=model, env=env, player_idx=0, env_indices_np=None,
                        obs_actor_gpu=o_act, obs_priv_gpu=None,
                        tmask_gpu=tm_g, pmask_gpu=pm_g, place_bits_gpu=cb_g, map_ids_gpu=mi_g,
                        awake_mask_gpu=aw_g, h=h, hc=None,
                        bit_masks_64=bit_masks_64, bit_masks_24=bit_masks_24, bit_masks_16=bit_masks_16,
                        oracle_static_keys=oracle_keys, oracle_cand_xy=cand_xy_g, static_map_grid=None,
                        z_gpu=z_gpu, greedy=False, compute_logp=False, amp_dtype=amp_dtype,
                    )
                    h = out["h"]

                    env.step_v5_into_bf16(
                        out["at_np"], out["arg1_np"], out["arg2_np"],
                        None, None, None,
                        obs_np, tm_np, pm_np,
                        rew_np, done_np, rnd_np, win_np, aw_np, dt_np,
                        place_mode="oracle_ptr",
                        cand_bits_p0=cand_np,
                        map_ids=mids_np,
                    )

                    done_mask = done_np > 0.5
                    if done_mask.any():
                        just_done = done_mask & (~finished)
                        for i in np.flatnonzero(just_done):
                            finished[i] = True
                            outcomes[i] = int(win_np[i])
                            end_rounds[i] = int(rnd_np[i])
                        h[:, torch.from_numpy(done_mask).to(device), :] = 0.0

                w = int((outcomes > 0).sum())
                d = int((outcomes == 0).sum())
                l = int((outcomes < 0).sum())
                n_m = w + d + l
                wr, lo, hi = wilson_ci(w + 0.5 * d, n_m)
                per_map_by_model[m_name][slug] = {
                    "n": n_m,
                    "wins": w,
                    "draws": d,
                    "losses": l,
                    "wdl": f"{w}-{d}-{l}",
                    "wr_pct": round(100.0 * wr, 2),
                    "ci95_pct": [round(100.0 * lo, 2), round(100.0 * hi, 2)],
                    "avg_round": round(float(end_rounds.mean()), 2),
                }
                if slug != "offside":
                    ood_acc[m_name][0] += w
                    ood_acc[m_name][1] += d
                    ood_acc[m_name][2] += l
                    ood_acc[m_name][3].extend(end_rounds.tolist())

        elapsed_bot = round(time.perf_counter() - t_bot, 2)
        for m_name in eval_models:
            ood_w, ood_d, ood_l, ood_rnds = ood_acc[m_name]
            ood_n = ood_w + ood_d + ood_l
            ood_wr, ood_lo, ood_hi = wilson_ci(ood_w + 0.5 * ood_d, ood_n)
            per_map = per_map_by_model[m_name]
            results_by_model[m_name]["bots"][bot_name] = {
                "per_map": per_map,
                "ood_pooled": {
                    "n": ood_n,
                    "wins": ood_w,
                    "draws": ood_d,
                    "losses": ood_l,
                    "wdl": f"{ood_w}-{ood_d}-{ood_l}",
                    "wr_pct": round(100.0 * ood_wr, 2),
                    "ci95_pct": [round(100.0 * ood_lo, 2), round(100.0 * ood_hi, 2)],
                    "avg_round": round(float(np.mean(ood_rnds)), 2),
                },
                "elapsed_s": elapsed_bot,
            }
            _log(
                f"[A4] {m_name:18s} vs {bot_name:11s}: Offside={per_map['offside']['wr_pct']:5.1f}% "
                f"| OOD(9 maps)={100.0*ood_wr:5.2f}% [{100.0*ood_lo:4.1f}, {100.0*ood_hi:4.1f}] ({ood_w}-{ood_d}-{ood_l}) "
                f"| AvgR_OOD={float(np.mean(ood_rnds)):.2f} ({elapsed_bot:.1f}s)"
            )

    # Compute overall pooled OOD (both bots combined = 900 OOD games/model)
    for m_name in eval_models:
        tot_w = sum(results_by_model[m_name]["bots"][bn]["ood_pooled"]["wins"] for bn, _ in bots)
        tot_d = sum(results_by_model[m_name]["bots"][bn]["ood_pooled"]["draws"] for bn, _ in bots)
        tot_l = sum(results_by_model[m_name]["bots"][bn]["ood_pooled"]["losses"] for bn, _ in bots)
        tot_n = tot_w + tot_d + tot_l
        wr, lo, hi = wilson_ci(tot_w + 0.5 * tot_d, tot_n)
        results_by_model[m_name]["ood_pooled_all_bots"] = {
            "n": tot_n,
            "wins": tot_w,
            "draws": tot_d,
            "losses": tot_l,
            "wdl": f"{tot_w}-{tot_d}-{tot_l}",
            "wr_pct": round(100.0 * wr, 2),
            "ci95_pct": [round(100.0 * lo, 2), round(100.0 * hi, 2)],
        }

    return {
        "maps": STRESS_MAPS,
        "games_per_map": games_per_map,
        "bots": [b[0] for b in bots],
        "models": results_by_model,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase A — 5-Minute Strategic Reality Check")
    ap.add_argument("--out-json", type=str, default="logs/r10_probes/phase_a_reality_check.json")
    ap.add_argument("--a1-seeds", type=int, default=200)
    ap.add_argument("--a2-seeds", type=int, default=10)
    ap.add_argument("--a3-snaps", type=int, default=200)
    ap.add_argument("--a4-games-per-map", type=int, default=50)
    args = ap.parse_args()

    t_all = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(202610)
    np.random.seed(202610)

    sim_hash_val = str(btdb_env.sim_hash(DATA_DIR, [OFFSIDE_MAP]))
    sim2real_mask = tv5.build_sim2real_obs_mask(int(btdb_env.V5_OBS_DIM), device, amp_dtype)
    _log(
        f"Starting Phase A on device={device} dtype={amp_dtype} "
        f"sim_hash={sim_hash_val[:16]}... V5_OBS_DIM={btdb_env.V5_OBS_DIM} V5_NUM_TYPES={btdb_env.V5_NUM_TYPES}"
    )

    models: Dict[str, Any] = {}
    metas: Dict[str, Dict[str, Any]] = {}
    for name, ckpt_path in TARGET_CKPTS.items():
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")
        m, meta = _load_v5_for_eval(
            ckpt_path, device, amp_dtype,
            strategy_z="",
            expected_sim_hash=sim_hash_val,
            allow_hash_mismatch=False,
        )
        models[name] = m
        metas[name] = meta
        _log(
            f"Loaded {name:18s}: upd={meta['update']} obs={meta['obs_dim']} "
            f"ep_lk={meta['has_ep_locked_feature']} z={meta['strategy_z']} dis_res={meta['disable_reserve']}"
        )

    part_a1 = run_part_a1_vs_dfa_ref(
        models=models,
        metas=metas,
        sim2real_mask=sim2real_mask,
        device=device,
        amp_dtype=amp_dtype,
        n_seeds=args.a1_seeds,
    )
    part_a2 = run_part_a2_kill_forensics(
        model_exp=models["exp_g4_self"],
        meta_exp=metas["exp_g4_self"],
        model_s1=models["v5_psro_g4_s1"],
        meta_s1=metas["v5_psro_g4_s1"],
        sim2real_mask=sim2real_mask,
        device=device,
        amp_dtype=amp_dtype,
        n_seeds=args.a2_seeds,
    )
    part_a3 = run_part_a3_fork_h2h(
        models=models,
        metas=metas,
        sim2real_mask=sim2real_mask,
        device=device,
        amp_dtype=amp_dtype,
        n_snaps=args.a3_snaps,
    )
    part_a4 = run_part_a4_multimap_stress(
        models=models,
        metas=metas,
        sim2real_mask=sim2real_mask,
        device=device,
        amp_dtype=amp_dtype,
        games_per_map=args.a4_games_per_map,
    )

    elapsed_total = round(time.perf_counter() - t_all, 2)
    report: Dict[str, Any] = {
        "timestamp_utc": _utc_now(),
        "elapsed_s": elapsed_total,
        "env": {
            "sim_hash": sim_hash_val,
            "sim_physics_version": str(getattr(btdb_env, "SIM_PHYSICS_VERSION", "unknown")),
            "v5_obs_dim": int(btdb_env.V5_OBS_DIM),
            "v5_num_types": int(btdb_env.V5_NUM_TYPES),
            "device": str(device),
            "dtype": str(amp_dtype),
            "sim2real": True,
            "temperature": 1.0,
            "ep_locked_eval": 0.0,
        },
        "checkpoints": metas,
        "part_a1_vs_dfa_ref": part_a1,
        "part_a2_kill_forensics": part_a2,
        "part_a3_fork_h2h": part_a3,
        "part_a4_multimap_stress": part_a4,
    }

    out_path = REPO_ROOT / args.out_json
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _log(f"ALL 4 PARTS COMPLETE in {elapsed_total:.1f}s -> saved {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
