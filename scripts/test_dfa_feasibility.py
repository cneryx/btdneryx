"""
Experiment #1 — Establish Whether Economically Efficient, Defensively Competent DFA
Actually Wins in `btdb-sim-v2026.3-gate0-frozen`.

Pits a map-agnostic, upgraded-Farm Defensive DFA Reference Player (using V5 24-slot
pointer + oracle_ptr action space at exact frame_skip=6 / 3.33 Hz) against:
  1. v4_macro_v1           (native v4 policy via step_mixed_v4_v5_into_bf16, sim2real=True, N=200 mirror-balanced)
  2. exploiter_vs_macro_v1 (native v4 policy via step_mixed_v4_v5_into_bf16, sim2real=True, N=200 mirror-balanced)
  3. v4_champ_v3           (native v4 policy via step_mixed_v4_v5_into_bf16, sim2real=True, N=200 mirror-balanced)
  4. Grandmaster           (scripted Rust DFA bot, bot_mode=21, N=200)
  5. Self-Mirror           (DFA Ref vs DFA Ref, N=100, R30+ endurance test)

Zero Rust or TOML edits; sim_hash remains bit-identical.
"""

from __future__ import annotations

import argparse
import collections
import datetime as _dt
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
    apply_sim2real_obs_mask as apply_v4_sim2real,
    build_sim2real_obs_mask as build_v4_sim2real_mask,
    load_spatial_model,
)
from rl.train_v5 import (
    NUM_TOWER_SLOTS,
    OWN_TOWERS_END,
    OWN_TOWERS_START,
    TOWER_FEAT_DIM,
    V5_NUM_PTR_TYPES,
    V5_NUM_TYPES,
    V5_OBS_DIM,
    V5_ORACLE_K_DEFAULT,
    _make_bit_masks_64,
)
from scripts.eval_v5_scoreboard import wilson_ci

# Exact V5 action indices (verified against btdb_env.V5_ACTION_NAMES)
ACT_WAIT1 = 0
ACT_PLACE_DART = 3
ACT_PLACE_FARM = 4
ACT_PLACE_ACE = 5
ACT_UPGRADE_P1 = 6
ACT_UPGRADE_P2 = 7
ACT_SELL = 8
ACT_SET_TARGET_FIRST = 9
ACT_SET_TARGET_LAST = 10
ACT_SET_TARGET_STRONG = 11
ACT_SET_TARGET_CLOSE = 12
ACT_SET_ACE_CIRCLE = 13
ACT_SET_ACE_FIG_INF = 14
ACT_SET_ACE_FIG8 = 15
ACT_ABILITY = 16
ACT_COLLECT_BANK = 17
ACT_TOWER_BOOST = 24
ACT_BLOON_BOOST = 25
ACT_SPIKES_SENT_EXIT = 26
ACT_SPIKES_AI_EXIT = 27

# Exact V5 Send action indices
ACT_SEND_GROUPED_REDS = 28
ACT_SEND_GROUPED_BLUES = 30
ACT_SEND_SPACED_PINKS = 31
ACT_SEND_GROUPED_GREENS = 32
ACT_SEND_GROUPED_YELLOWS = 34
ACT_SEND_FC_CERAMIC = 44
ACT_SEND_MOAB = 45
ACT_SEND_FC_MOAB = 46
ACT_SEND_BFB = 47
ACT_SEND_FC_BFB = 48
ACT_SEND_ZOMG = 49
ACT_SEND_FC_ZOMG = 50

# Exact tower costs from data/towers.toml (sell_ratio = 0.80)
SELL_RATIO = 0.80
DART_BASE = 200.0
DART_P1 = (90.0, 160.0, 500.0, 1900.0)
DART_P2 = (140.0, 170.0, 475.0, 8000.0)

FARM_BASE = 1100.0
FARM_P1 = (400.0, 1400.0, 3200.0, 12500.0)
FARM_P2 = (500.0, 3500.0, 2800.0, 5700.0)

ACE_BASE = 850.0
ACE_P1 = (500.0, 500.0, 1800.0, 16000.0)
ACE_P2 = (200.0, 350.0, 3300.0, 17000.0)

BLOON_NAMES = (
    "Red", "Blue", "Green", "Yellow", "Pink", "Black", "White",
    "Lead", "Zebra", "Rainbow", "Ceramic", "MOAB", "BFB", "ZOMG",
)

OPP_TOWERS_START = OWN_TOWERS_END  # 508
OPP_TOWERS_END = OPP_TOWERS_START + NUM_TOWER_SLOTS * TOWER_FEAT_DIM  # 796
AI_HIST_START = 28
SENT_HIST_START = 802


def tower_invested_cost(kind: int, p1: int, p2: int) -> float:
    if kind == 0:
        return DART_BASE + sum(DART_P1[:p1]) + sum(DART_P2[:p2])
    if kind == 1:
        return FARM_BASE + sum(FARM_P1[:p1]) + sum(FARM_P2[:p2])
    if kind == 2:
        return ACE_BASE + sum(ACE_P1[:p1]) + sum(ACE_P2[:p2])
    return 0.0


def upgrade_cost(kind: int, path: int, p1: int, p2: int) -> Optional[float]:
    cur = p1 if path == 0 else p2
    other = p2 if path == 0 else p1
    if cur >= 4 or (cur >= 2 and other >= 3):
        return None
    if kind == 0:
        return DART_P1[cur] if path == 0 else DART_P2[cur]
    if kind == 1:
        return FARM_P1[cur] if path == 0 else FARM_P2[cur]
    if kind == 2:
        return ACE_P1[cur] if path == 0 else ACE_P2[cur]
    return None


def compute_net_worth_from_obs(obs_f32: np.ndarray, own: bool = True) -> Tuple[float, float, float]:
    """Returns (cash, sellable_board_value, total_net_worth) from unmasked V5 obs row."""
    cash_idx = 7 if own else 16
    cash = max(0.0, math.exp(float(obs_f32[cash_idx]) * 12.0) - 1.0)
    t_start = OWN_TOWERS_START if own else OPP_TOWERS_START
    sellable = 0.0
    bank_val = 0.0
    for s in range(NUM_TOWER_SLOTS):
        b = t_start + s * TOWER_FEAT_DIM
        if obs_f32[b] <= 0.5:
            continue
        if obs_f32[b + 1] > 0.5:
            kind = 0
        elif obs_f32[b + 2] > 0.5:
            kind = 1
        elif obs_f32[b + 3] > 0.5:
            kind = 2
        else:
            continue
        p1 = int(round(float(obs_f32[b + 6]) * 4.0))
        p2 = int(round(float(obs_f32[b + 7]) * 4.0))
        sellable += SELL_RATIO * tower_invested_cost(kind, p1, p2)
        if kind == 1 and p2 >= 3:
            cap = 20000.0 if p2 >= 4 else 5000.0
            bank_val += float(obs_f32[b + 10]) * cap
    return cash, sellable + bank_val, cash + sellable + bank_val


def decode_bloon_hist(hist96: np.ndarray) -> Dict[str, Any]:
    """Decodes a 16x6 bloon histogram slice into threat metrics."""
    total_rbe = 0.0
    rbe_past_35 = 0.0
    rbe_past_40 = 0.0
    rbe_past_45 = 0.0
    rbe_past_55 = 0.0
    rbe_past_65 = 0.0
    rbe_past_75 = 0.0
    max_frac = 0.0
    max_layer = -1
    max_layer_past_35 = -1
    has_camo = False
    has_regrow = False
    has_lead = False
    moab_hp = 0.0
    moab_hp_past_35 = 0.0
    moab_hp_past_40 = 0.0
    max_moab_frac = 0.0

    for b in range(16):
        o = b * 6
        rbe_log = float(hist96[o])
        if rbe_log <= 1e-4:
            continue
        rbe = math.exp(rbe_log * 10.0) - 1.0
        frac = (b + 0.5) / 16.0
        layer = int(round(float(hist96[o + 2]) * 14.0)) - 1
        camo_f = float(hist96[o + 3])
        regrow_f = float(hist96[o + 4])
        m_hp = float(hist96[o + 5]) * 4000.0

        total_rbe += rbe
        if frac > max_frac:
            max_frac = frac
        if layer > max_layer:
            max_layer = layer
        if frac >= 0.35:
            rbe_past_35 += rbe
            if layer > max_layer_past_35:
                max_layer_past_35 = layer
            if m_hp > 1.0:
                moab_hp_past_35 += m_hp
        if frac >= 0.40:
            rbe_past_40 += rbe
            if m_hp > 1.0:
                moab_hp_past_40 += m_hp
        if frac >= 0.45:
            rbe_past_45 += rbe
        if frac >= 0.55:
            rbe_past_55 += rbe
        if frac >= 0.65:
            rbe_past_65 += rbe
        if frac >= 0.75:
            rbe_past_75 += rbe
        if camo_f > 0.05:
            has_camo = True
        if regrow_f > 0.05:
            has_regrow = True
        if layer == 7:
            has_lead = True
        if m_hp > 1.0:
            moab_hp += m_hp
            if frac > max_moab_frac:
                max_moab_frac = frac

    return {
        "rbe": total_rbe,
        "rbe_35": rbe_past_35,
        "rbe_40": rbe_past_40,
        "rbe_45": rbe_past_45,
        "rbe_55": rbe_past_55,
        "rbe_65": rbe_past_65,
        "rbe_75": rbe_past_75,
        "max_frac": max_frac,
        "max_layer": max_layer,
        "max_layer_35": max_layer_past_35,
        "has_camo": has_camo,
        "has_regrow": has_regrow,
        "has_lead": has_lead,
        "moab_hp": moab_hp,
        "moab_hp_35": moab_hp_past_35,
        "moab_hp_40": moab_hp_past_40,
        "max_moab_frac": max_moab_frac,
    }


def build_oracle_role_priority(
    map_path: str,
    data_dir: str,
    v5_cand_xy_map0: np.ndarray,
    v5_cand_feats_map0: np.ndarray,
) -> Dict[str, List[int]]:
    """
    Map-agnostic placement priority lists!
    Calls `btdb_env.compute_placement_oracle(map_path, grid_step=8.0, top_k=64, min_dist_px=24.0)`
    and maps each role's ranked spots onto the nearest V5 oracle_ptr candidate index (0..127).
    Also constructs `dart_jugg_exit`: highest-scoring `dart_jugg` candidates with `sent_frac >= 0.65`
    selected purely from `cand_feats[0, :, 15]` (`sent_frac`), 100% map-agnostic across all 66 maps.
    """
    oracle = btdb_env.compute_placement_oracle(
        map_path=map_path,
        data_dir=data_dir,
        grid_step=8.0,
        top_k=64,
        min_dist_px=24.0,
    )
    role_to_kind = {
        "dart_trip": 0,
        "dart_jugg": 0,
        "dart_smfc": 0,
        "farm_pack": 1,
        "ace_ods": 2,
    }
    out: Dict[str, List[int]] = {}
    for role, kind in role_to_kind.items():
        top_k_xy = np.asarray(oracle[role]["top_k"], dtype=np.float32)[:, :2]
        cand_xy = np.asarray(v5_cand_xy_map0[kind], dtype=np.float32)  # (128, 2)
        seen = set()
        order: List[int] = []
        for xy in top_k_xy:
            d2 = np.sum((cand_xy - xy[None, :]) ** 2, axis=-1)
            idx = int(np.argmin(d2))
            if idx not in seen:
                seen.add(idx)
                order.append(idx)
        for idx in range(cand_xy.shape[0]):
            if idx not in seen:
                order.append(idx)
        out[role] = order

    # Map-agnostic exit-zone Juggernaut list: top dart_jugg candidates with sent_frac >= 0.65
    dart_feats = np.asarray(v5_cand_feats_map0[0], dtype=np.float32)  # (128, 17)
    valid_mask = dart_feats[:, 0] > 0.5
    sent_fracs = dart_feats[:, 15]
    score_sent = dart_feats[:, 7]

    jugg_exit_order: List[int] = []
    seen_exit = set()
    # 1. Preserve dart_jugg oracle ranking for candidates with sent_frac >= 0.65
    for idx in out["dart_jugg"]:
        if valid_mask[idx] and sent_fracs[idx] >= 0.65 and idx not in seen_exit:
            seen_exit.add(idx)
            jugg_exit_order.append(idx)
    # 2. Any remaining valid kind-0 candidates with sent_frac >= 0.65 by score_sent descending
    rem_exit = [
        idx for idx in range(dart_feats.shape[0])
        if valid_mask[idx] and sent_fracs[idx] >= 0.65 and idx not in seen_exit
    ]
    rem_exit.sort(key=lambda idx: -float(score_sent[idx]))
    for idx in rem_exit:
        seen_exit.add(idx)
        jugg_exit_order.append(idx)
    # 3. Fallback to standard dart_jugg order
    for idx in out["dart_jugg"]:
        if idx not in seen_exit:
            seen_exit.add(idx)
            jugg_exit_order.append(idx)
    out["dart_jugg_exit"] = jugg_exit_order

    # Map-agnostic exit-zone Trip Dart cleanup list: highest score_sent with sent_frac >= 0.78
    # Covers Sent-exit loop so child bloons popped by exit Jugg (Blacks/Pinks) are vaporized cleanly!
    trip_exit_order = [
        idx for idx in range(dart_feats.shape[0])
        if valid_mask[idx] and sent_fracs[idx] >= 0.78
    ]
    trip_exit_order.sort(key=lambda idx: -float(score_sent[idx]))
    seen_te = set(trip_exit_order)
    for idx in out["dart_trip"]:
        if idx not in seen_te:
            seen_te.add(idx)
            trip_exit_order.append(idx)
    out["dart_trip_exit"] = trip_exit_order
    return out


class DFAReferenceController:
    """
    Authentic BTDB1 High-Elo Upgraded-Farm Defensive DFA Controller.
    Uses ONLY public/own observations + legal V5 masks + map-agnostic placement oracle.
    """

    def __init__(
        self,
        role_priority: Dict[str, List[int]],
        cand_feats_map0: np.ndarray,
        mode: str = "outscale",
        close_round: int = 20,
    ) -> None:
        self.role_priority = role_priority
        self.mode = mode  # "outscale" | "endurance_mirror" | "endurance_gm"
        self.close_round = close_round
        # Store valid Dart candidate normalized (x, y) & sent_frac for map-agnostic zone lookup
        df0 = np.asarray(cand_feats_map0[0], dtype=np.float32)
        v = df0[:, 0] > 0.5
        self._dart_xy_norm = df0[v, 1:3].copy()
        self._dart_sent_frac = df0[v, 15].copy()

    def _dart_sent_frac_lookup(self, x_norm: float, y_norm: float) -> float:
        if self._dart_xy_norm.shape[0] == 0:
            return 0.5
        dx = self._dart_xy_norm[:, 0] - x_norm
        dy = self._dart_xy_norm[:, 1] - y_norm
        idx = int(np.argmin(dx * dx + dy * dy))
        return float(self._dart_sent_frac[idx])

    @staticmethod
    def _bit_is_set_128(bits2: np.ndarray, idx: int) -> bool:
        word = idx >> 6
        bit = idx & 63
        return bool((int(bits2[word]) >> bit) & 1)

    @staticmethod
    def _ptr_legal(pm_row: np.ndarray, act_type: int, slot: int) -> bool:
        return bool((int(pm_row[act_type - 6]) >> slot) & 1)

    def _first_legal_cand(self, cand_bits_kind: np.ndarray, role: str) -> Optional[int]:
        for idx in self.role_priority[role]:
            if self._bit_is_set_128(cand_bits_kind, idx):
                return idx
        return None

    def act_single(
        self,
        obs_f32: np.ndarray,
        tm_row: np.ndarray,
        pm_row: np.ndarray,
        cand_bits: np.ndarray,
    ) -> Tuple[int, int, int]:
        # 1. Decode own public scalars
        rnd = int(round(float(obs_f32[0]) * 40.0))
        cash = max(0.0, math.exp(float(obs_f32[7]) * 12.0) - 1.0)
        lives = float(obs_f32[9]) * 150.0
        tb_active = float(obs_f32[11]) > 0.5
        bb_active = float(obs_f32[14]) > 0.5
        opp_bb = float(obs_f32[22]) > 0.5
        active_spike_norm = float(obs_f32[26])

        # 2. Decode own towers (24 slots)
        darts: List[Dict[str, Any]] = []
        farms: List[Dict[str, Any]] = []
        aces: List[Dict[str, Any]] = []
        total_towers = 0
        for s in range(NUM_TOWER_SLOTS):
            b = OWN_TOWERS_START + s * TOWER_FEAT_DIM
            if obs_f32[b] <= 0.5:
                continue
            total_towers += 1
            p1 = int(round(float(obs_f32[b + 6]) * 4.0))
            p2 = int(round(float(obs_f32[b + 7]) * 4.0))
            ab_ready = float(obs_f32[b + 8]) > 0.5
            smfc_on = float(obs_f32[b + 9]) > 0.5
            bank_norm = float(obs_f32[b + 10])
            mode_val = float(obs_f32[b + 11])
            tx = float(obs_f32[b + 4])
            ty = float(obs_f32[b + 5])
            info = {
                "slot": s,
                "p1": p1,
                "p2": p2,
                "ab_ready": ab_ready,
                "smfc_on": smfc_on,
                "bank_norm": bank_norm,
                "mode_val": mode_val,
                "x": tx,
                "y": ty,
            }
            if obs_f32[b + 1] > 0.5:
                info["kind"] = 0
                info["sell_val"] = SELL_RATIO * tower_invested_cost(0, p1, p2)
                sf = self._dart_sent_frac_lookup(tx, ty)
                info["sent_frac"] = sf
                info["is_exit"] = sf >= 0.62
                darts.append(info)
            elif obs_f32[b + 2] > 0.5:
                info["kind"] = 1
                info["sell_val"] = SELL_RATIO * tower_invested_cost(1, p1, p2)
                farms.append(info)
            elif obs_f32[b + 3] > 0.5:
                info["kind"] = 2
                info["sell_val"] = SELL_RATIO * tower_invested_cost(2, p1, p2)
                aces.append(info)

        # Categorize own towers
        juggs = [d for d in darts if d["p1"] >= 3]
        juggs_t4 = [d for d in darts if d["p1"] >= 4]
        non_jugg_darts = [d for d in darts if d["p1"] < 3]
        smfcs = [d for d in darts if d["p2"] >= 4]
        trips = [d for d in darts if d["p2"] == 3]
        ods_aces = [a for a in aces if a["p2"] == 3]
        gz_aces = [a for a in aces if a["p2"] >= 4]
        ready_gz = [a for a in gz_aces if a["ab_ready"] and self._ptr_legal(pm_row, ACT_ABILITY, a["slot"])]
        cd_gz = [a for a in gz_aces if not a["ab_ready"]]
        ready_smfc = [d for d in smfcs if d["ab_ready"] and self._ptr_legal(pm_row, ACT_ABILITY, d["slot"])]
        cd_smfc = [d for d in smfcs if not d["ab_ready"]]
        smfc_active_now = any(d["smfc_on"] for d in darts)

        farms_00 = [f for f in farms if f["p1"] == 0 and f["p2"] == 0]
        farms_10 = [f for f in farms if f["p1"] == 1 and f["p2"] < 3]
        farms_20 = [f for f in farms if f["p1"] == 2 and f["p2"] < 3]
        farms_30 = [f for f in farms if f["p1"] == 3]
        farms_40 = [f for f in farms if f["p1"] == 4 and f["p2"] < 2]
        farms_42 = [f for f in farms if f["p1"] == 4 and f["p2"] >= 2]
        n_plant_plus = len(farms_20) + len(farms_30) + len(farms_40) + len(farms_42)
        n_repub_plus = len(farms_30) + len(farms_40) + len(farms_42)
        n_brf = len(farms_40) + len(farms_42)

        # 3. Decode live threats from own AI & Sent histograms
        ai = decode_bloon_hist(obs_f32[AI_HIST_START : AI_HIST_START + 96])
        sent = decode_bloon_hist(obs_f32[SENT_HIST_START : SENT_HIST_START + 96])

        total_moab_hp = ai["moab_hp"] + sent["moab_hp"]
        max_moab_frac = max(ai["max_moab_frac"], sent["max_moab_frac"])
        early_pink_pressure = (rnd <= 9) and (sent["max_layer"] >= 4 or sent["rbe"] >= 18.0)
        lead_pressure = (
            sent["has_lead"]
            or (rnd >= 11 and sent["max_layer"] >= 7 and sent["rbe"] >= 35.0)
        )
        # Bug-3 fix: recognize layer-8 Zebras (not only layer >= 9) & opponent Bloon Boost in R13+ rush checks
        r13_zebra_rush = (
            rnd >= 13
            and rnd <= 16
            and (
                (sent["max_layer"] >= 8 and sent["rbe"] >= 90.0)
                or (opp_bb and sent["rbe"] >= 70.0)
                or sent["rbe"] >= 200.0
            )
        )
        heavy_rush = (
            (sent["rbe"] >= 240.0 and rnd >= 12)
            or (sent["has_regrow"] and sent["rbe"] >= 100.0 and rnd >= 12)
            or (sent["max_layer"] >= 8 and sent["rbe"] >= 120.0 and rnd >= 13)
            or (opp_bb and sent["rbe"] >= 70.0 and rnd >= 11)
            or (sent["max_layer"] >= 9 and sent["rbe"] >= 130.0)
            or (sent["max_layer"] >= 10 and sent["rbe"] >= 90.0)
            or (sent["moab_hp"] > 50.0)
        )
        # Emergency GZ trigger: sell farms for GZ when BFB/multi-MOAB or lethal Ceramics/Rainbows threaten exit!
        # Note: BFB pops into 4 MOABs + 16 Ceramics which 1-pierce SMFC cannot stop alone past frac=0.40!
        moab_lethal = (
            (sent["moab_hp"] >= 350.0 and sent["max_moab_frac"] >= 0.35)
            or (sent["moab_hp"] >= 120.0 and sent["max_moab_frac"] >= 0.55)
            or (sent["moab_hp"] >= 120.0 and sent["max_moab_frac"] >= 0.40 and not smfc_active_now and not ready_smfc)
            or (total_moab_hp >= 550.0 and max_moab_frac >= 0.42)
        )
        bloon_lethal = (
            (sent["max_layer_35"] >= 10 and sent["rbe_40"] >= 180.0)
            or (sent["max_layer_35"] >= 8 and sent["rbe_40"] >= 260.0 and not smfc_active_now)
            or (sent["has_regrow"] and sent["max_layer"] >= 8 and sent["rbe"] >= 280.0 and sent["max_frac"] >= 0.40 and not smfc_active_now)
            or (sent["rbe_45"] >= 260.0 and rnd >= 18)
            or (sent["rbe_45"] >= 320.0 and rnd >= 13 and not smfc_active_now)
            or (sent["rbe_55"] >= 140.0 and rnd >= 18)
            or (sent["rbe_55"] >= 180.0 and rnd >= 13)
            or (sent["rbe_65"] >= 110.0 and rnd >= 13)
            or (ai["rbe_40"] >= 180.0 and rnd >= 25)
            or (ai["rbe_55"] >= 260.0 and not smfc_active_now and not ready_smfc)
            or (ai["max_frac"] >= 0.78 and ai["rbe"] >= 160.0 and not smfc_active_now and not ready_smfc)
        )
        extreme_rush = moab_lethal or bloon_lethal

        # =====================================================================
        # PRIORITY 1: FREE INSTANT MICRO (GZ / SMFC / Spikes / Boost / Target)
        # =====================================================================

        # 1a. Trigger ready Ground Zero immediately on real threat
        if ready_gz:
            gz_trigger = (
                (sent["rbe"] >= 300.0 and sent["max_frac"] >= 0.30)
                or (sent["rbe_45"] >= 150.0)
                or (sent["rbe_65"] >= 80.0 and rnd >= 13)
                or (sent["moab_hp"] >= 350.0 and sent["max_moab_frac"] >= 0.25)
                or (sent["moab_hp"] >= 120.0 and sent["max_moab_frac"] >= 0.30 and not smfc_active_now)
                or (total_moab_hp >= 350.0 and max_moab_frac >= 0.35)
                or (ai["rbe_55"] >= 180.0)
                or (ai["max_frac"] >= 0.72 and ai["rbe"] >= 90.0)
            )
            if gz_trigger:
                return (ACT_ABILITY, ready_gz[0]["slot"], 0)

        # 1b. Trigger ready SMFC on MOABs / heavy rushes / late AI
        # (If we have < 6 non-Jugg Darts and spare $200 cash while threat is still early, drop a $200 Dart first!)
        if ready_smfc and not smfc_active_now:
            smfc_trigger = (
                (total_moab_hp >= 120.0 and max_moab_frac >= 0.08)
                or (sent["max_layer"] >= 10 and sent["rbe"] >= 80.0 and sent["max_frac"] >= 0.18)
                or (sent["max_layer"] >= 8 and sent["rbe"] >= 160.0 and sent["max_frac"] >= 0.20)
                or (sent["rbe"] >= 260.0 and sent["max_frac"] >= 0.25)
                or (sent["rbe_55"] >= 100.0 and rnd >= 15)
                or (ai["rbe_45"] >= 160.0)
                or (ai["rbe"] >= 350.0)
            )
            if smfc_trigger:
                if (
                    len(non_jugg_darts) < 6
                    and total_towers < 21
                    and cash >= DART_BASE
                    and max_moab_frac < 0.30
                    and sent["max_frac"] < 0.45
                    and tm_row[ACT_PLACE_DART]
                ):
                    cand = self._first_legal_cand(cand_bits[0], "dart_smfc")
                    if cand is not None:
                        return (ACT_PLACE_DART, cand, 0)
                return (ACT_ABILITY, ready_smfc[0]["slot"], 0)

        # 1c. Emergency Red Hot Spikes before leaking (Bug-1 fix: do not dump all 3 spikes on R4-R11 spaced eco!)
        if tm_row[ACT_SPIKES_SENT_EXIT] and active_spike_norm < 0.20:
            if (
                (rnd >= 12 and (sent["rbe_75"] >= 25.0 or (sent["max_frac"] >= 0.82 and sent["rbe"] >= 40.0)))
                or (lives <= 35.0 and (sent["rbe_75"] >= 10.0 or (sent["max_frac"] >= 0.80 and sent["rbe"] >= 12.0)))
            ):
                return (ACT_SPIKES_SENT_EXIT, 0, 0)
        if tm_row[ACT_SPIKES_AI_EXIT] and active_spike_norm < 0.20:
            if (rnd >= 12 and ai["rbe_75"] >= 45.0) or (lives <= 35.0 and (ai["rbe_75"] >= 15.0 or (ai["max_frac"] >= 0.85 and ai["rbe"] >= 12.0))):
                return (ACT_SPIKES_AI_EXIT, 0, 0)

        # 1d. Emergency Tower Boost (Bug-2 & Bug-3 fix: do not burn TBs on R6-R12 spaced eco; recognize R13 Zebras/opp BB!)
        if tm_row[ACT_TOWER_BOOST] and not tb_active:
            tb_trigger = (
                (sent["rbe_55"] >= 160.0 and rnd >= 10)
                or (sent["rbe_55"] >= 40.0 and lives <= 40.0)
                or (sent["max_layer"] >= 8 and sent["rbe"] >= 110.0 and sent["max_frac"] >= 0.22 and rnd >= 13)
                or (opp_bb and sent["rbe"] >= 70.0 and sent["max_frac"] >= 0.18 and rnd >= 13)
                or (sent["rbe_45"] >= 160.0 and rnd >= 13)
                or (sent["moab_hp"] >= 150.0 and sent["max_moab_frac"] >= 0.25 and not ready_gz and not smfc_active_now)
                or (ai["rbe_65"] >= 180.0 and not ready_gz)
            )
            if tb_trigger:
                return (ACT_TOWER_BOOST, 0, 0)

        # 1e. Smart Juggernaut targeting (Fix Root Cause #2!):
        # Strong normally snipes Leads/Rainbows/Ceramics, EXCEPT Zebras (layer 8) / Rainbows (layer 9)
        # outrank Leads (layer 7)! Switch exit-zone Jugg to First whenever Leads/mixed threats cross
        # sent_frac >= 0.50, and switch primary Jugg to First when Leads + Zebra/Rainbow coexist!
        for j in juggs:
            if j["is_exit"]:
                want_first = (
                    (sent["has_lead"] and sent["max_frac"] >= 0.50)
                    or (rnd >= 10 and sent["max_layer"] >= 8 and sent["max_frac"] >= 0.50)
                    or (sent["rbe_55"] >= 45.0)
                )
            else:
                want_first = (
                    sent["has_lead"] and sent["max_layer"] >= 8 and sent["max_frac"] >= 0.45
                )
            desired_act = ACT_SET_TARGET_FIRST if want_first else ACT_SET_TARGET_STRONG
            if self._ptr_legal(pm_row, desired_act, j["slot"]):
                return (desired_act, j["slot"], 0)

        # 1f. Set Ace flight path to Figure-8 (even at 0-1 Pineapple Ace so bombs cover Sent track!)
        for a in aces:
            if a["p2"] >= 1 and self._ptr_legal(pm_row, ACT_SET_ACE_FIG8, a["slot"]):
                return (ACT_SET_ACE_FIG8, a["slot"], 0)

        # 1g. Collect full Bank/BIA if any
        for f in farms:
            if f["p2"] >= 3 and f["bank_norm"] >= 0.90 and self._ptr_legal(pm_row, ACT_COLLECT_BANK, f["slot"]):
                return (ACT_COLLECT_BANK, f["slot"], 0)

        # =====================================================================
        # PRIORITY 2: EMERGENCY GZ ($17k SCREEN-WIPE) & BUY/RESELL-SMFC ($768-$8k)
        # =====================================================================
        # 2a. Emergency Buy-Nuke-Sell Ground Zero FIRST when threat is screen-wipe lethal (BFB/16 Ceramics/massive wave)!
        if extreme_rush and not ready_gz:
            non_gz_aces = sorted([a for a in aces if a["p2"] < 4], key=lambda x: -x["p2"])
            if non_gz_aces:
                tgt_ace = non_gz_aces[0]
                gz_rem_cost = sum(ACE_P2[tgt_ace["p2"] : 4])
            else:
                tgt_ace = None
                gz_rem_cost = ACE_BASE + sum(ACE_P2[:4])  # $21,700

            cd_gz_sell = sum(a["sell_val"] for a in cd_gz)
            farm_sell = sum(f["sell_val"] for f in farms)
            cd_smfc_sell = sum(d["sell_val"] for d in cd_smfc)
            spare_darts = [d for d in darts if d["p2"] < 4 and d["p1"] < 4]
            spare_dart_sell = sum(d["sell_val"] for d in spare_darts)
            liquid = cash + cd_gz_sell + farm_sell
            desperate = (
                sent["max_frac"] >= 0.55
                or max_moab_frac >= 0.50
                or sent["rbe_55"] >= 160.0
                or (ai["max_frac"] >= 0.75 and ai["rbe"] >= 160.0)
                or (ai["rbe_40"] >= 180.0 and rnd >= 25)
            )

            if liquid >= gz_rem_cost - 1.0 or (desperate and (liquid + cd_smfc_sell + spare_dart_sell) >= gz_rem_cost - 1.0):
                if tgt_ace is not None:
                    next_c = ACE_P2[tgt_ace["p2"]]
                    if cash >= next_c and self._ptr_legal(pm_row, ACT_UPGRADE_P2, tgt_ace["slot"]):
                        return (ACT_UPGRADE_P2, tgt_ace["slot"], 0)
                else:
                    if total_towers < NUM_TOWER_SLOTS and cash >= ACE_BASE and tm_row[ACT_PLACE_ACE]:
                        cand = self._first_legal_cand(cand_bits[2], "ace_ods")
                        if cand is not None:
                            return (ACT_PLACE_ACE, cand, 0)
                if cd_gz:
                    s_slot = cd_gz[0]["slot"]
                    if self._ptr_legal(pm_row, ACT_SELL, s_slot):
                        return (ACT_SELL, s_slot, 0)
                if farms:
                    cheapest_farm = min(farms, key=lambda x: (x["p1"], x["p2"], x["slot"]))
                    if self._ptr_legal(pm_row, ACT_SELL, cheapest_farm["slot"]):
                        return (ACT_SELL, cheapest_farm["slot"], 0)
                if desperate and cd_smfc:
                    if self._ptr_legal(pm_row, ACT_SELL, cd_smfc[0]["slot"]):
                        return (ACT_SELL, cd_smfc[0]["slot"], 0)
                if desperate and spare_darts:
                    cheapest_dart = min(spare_darts, key=lambda x: (x["sell_val"], x["slot"]))
                    if self._ptr_legal(pm_row, ACT_SELL, cheapest_dart["slot"]):
                        return (ACT_SELL, cheapest_dart["slot"], 0)

        # Trigger SMFC resell on SENT MOABs/BFBs/Ceramics/Rainbows/R13 Zebras OR lethal late-track AI rushes!
        smfc_sent_threat = (
            (sent["moab_hp"] >= 100.0 and sent["max_moab_frac"] >= 0.10)
            or (sent["max_layer"] >= 10 and sent["rbe"] >= 90.0 and sent["max_frac"] >= 0.22)
            or (sent["max_layer"] >= 9 and sent["rbe"] >= 220.0 and sent["max_frac"] >= 0.28)
            or (sent["max_layer"] >= 8 and sent["rbe"] >= 180.0 and sent["max_frac"] >= 0.25 and rnd >= 13)
            or (opp_bb and sent["max_layer"] >= 8 and sent["rbe"] >= 110.0 and sent["max_frac"] >= 0.20 and rnd >= 13)
            or (ai["moab_hp"] >= 250.0 and ai["max_moab_frac"] >= 0.45)
            or (ai["rbe_45"] >= 220.0 and rnd >= 19 and self.mode == "outscale")
        )

        # 2b. Authentic BTDB1 Buy-and-Resell SMFC micro ($768 net cost to reset 50s cooldown!)
        # If SMFC is on cooldown and a fresh MOAB/BFB/Ceramic rush arrives, sell cd_smfc ($7,388 refund)
        # (and recycle on-cooldown GZ / spare dart if cash is short by < $800!) -> upgrade Trip Dart ($8k)!
        if smfc_sent_threat and not ready_smfc and not smfc_active_now and cd_smfc and trips:
            farm_sell = sum(f["sell_val"] for f in farms)
            cd_gz_sell = sum(a["sell_val"] for a in cd_gz)
            extra_darts = [d for d in non_jugg_darts if d["p2"] < 3]
            extra_trip_sell = (trips[0]["sell_val"] if len(trips) >= 2 else 0.0)
            extra_dart_sell = sum(d["sell_val"] for d in extra_darts) + extra_trip_sell
            rebuy_liquid = cash + cd_smfc[0]["sell_val"] + farm_sell + cd_gz_sell + extra_dart_sell
            if rebuy_liquid >= DART_P2[3] - 1.0:
                if self._ptr_legal(pm_row, ACT_SELL, cd_smfc[0]["slot"]):
                    return (ACT_SELL, cd_smfc[0]["slot"], 0)

        # 2c. Emergency Buy-SMFC on live MOAB / heavy Ceramic rush if SMFC isn't built yet!
        # Prefer non-exit Trip Dart so exit-zone cleanup Trip Darts stay permanently on board!
        if smfc_sent_threat and len(smfcs) == 0 and len(trips) >= 1:
            best_t = max(trips, key=lambda d: (int(not d["is_exit"]), d["p1"], -d["slot"]))
            if cash >= DART_P2[3] and self._ptr_legal(pm_row, ACT_UPGRADE_P2, best_t["slot"]):
                return (ACT_UPGRADE_P2, best_t["slot"], 0)
            farm_sell = sum(f["sell_val"] for f in farms)
            cd_gz_sell = sum(a["sell_val"] for a in cd_gz)
            extra_darts = [d for d in non_jugg_darts if d["p2"] < 3]
            extra_trips = [d for d in trips if d["slot"] != best_t["slot"]]
            extra_dart_sell = sum(d["sell_val"] for d in extra_darts) + sum(d["sell_val"] for d in extra_trips)
            if (cash + farm_sell + cd_gz_sell + extra_dart_sell) >= DART_P2[3] - 1.0:
                if cd_gz and self._ptr_legal(pm_row, ACT_SELL, cd_gz[0]["slot"]):
                    return (ACT_SELL, cd_gz[0]["slot"], 0)
                if farms:
                    cheapest_farm = min(farms, key=lambda x: (x["p1"], x["p2"], x["slot"]))
                    if self._ptr_legal(pm_row, ACT_SELL, cheapest_farm["slot"]):
                        return (ACT_SELL, cheapest_farm["slot"], 0)
                if extra_darts:
                    cheapest_d = min(extra_darts, key=lambda x: (x["sell_val"], x["slot"]))
                    if self._ptr_legal(pm_row, ACT_SELL, cheapest_d["slot"]):
                        return (ACT_SELL, cheapest_d["slot"], 0)
                if extra_trips:
                    cheapest_t = min(extra_trips, key=lambda x: (int(x["is_exit"]), x["sell_val"], x["slot"]))
                    if self._ptr_legal(pm_row, ACT_SELL, cheapest_t["slot"]):
                        return (ACT_SELL, cheapest_t["slot"], 0)

        # Authentic BTDB1 GZ sell-back after nuking: recycle on-cooldown GZ ($17.5k refund!) immediately
        # when we sold Farms for it early/midgame (rnd <= 22 and len(farms) < 3) or need slots or have 2+ cd_gz!
        if cd_gz and not extreme_rush and (
            (len(farms) < 3 and rnd <= 22)
            or total_towers >= 21
            or len(cd_gz) >= 2
        ):
            s_slot = cd_gz[0]["slot"]
            if self._ptr_legal(pm_row, ACT_SELL, s_slot):
                return (ACT_SELL, s_slot, 0)

        # =====================================================================
        # PRIORITY 3: PROACTIVE & REACTIVE DEFENSE MILESTONES
        # =====================================================================

        # 3a. Opening Dart (R1) -> 0-1 -> 0-2 -> 0-3 Triple Dart
        if len(darts) == 0:
            if tm_row[ACT_PLACE_DART]:
                cand = self._first_legal_cand(cand_bits[0], "dart_trip")
                if cand is not None:
                    return (ACT_PLACE_DART, cand, 0)
            return (ACT_WAIT1, 0, 0)

        # Ensure first Dart is at least 0-2 by R3 (or under early pressure), and 0-3 by R4 (or pressure)
        early_trip_pool = [d for d in darts if d["p1"] == 0 and d["p2"] <= 3]
        if early_trip_pool and (len(trips) + len(smfcs)) == 0:
            lead_dart = max(early_trip_pool, key=lambda d: (d["p2"], -d["slot"]))
            need_02 = (rnd >= 3 or sent["rbe"] >= 10.0 or ai["rbe_55"] >= 10.0) and lead_dart["p2"] < 2
            need_03 = (rnd >= 4 or early_pink_pressure or sent["rbe"] >= 15.0 or ai["rbe_55"] >= 20.0) and lead_dart["p2"] < 3
            if need_02 or need_03:
                if self._ptr_legal(pm_row, ACT_UPGRADE_P2, lead_dart["slot"]):
                    return (ACT_UPGRADE_P2, lead_dart["slot"], 0)
                return (ACT_WAIT1, 0, 0)

        # 3b. Second Trip Dart proactively by R4 (placed on `dart_trip_exit`, sent_frac >= 0.78!)
        # Prevents R4-R8 Pink/Black leaks AND shreds Black/Pink children popped by exit Jugg at R10-R16!
        jugg_in_progress = any(d["p1"] >= 1 and d["p1"] < 4 and d["p2"] <= 2 for d in darts)
        target_early_trips = 3 if (rnd <= 7 and (sent["rbe"] >= 45.0 or (rnd >= 6 and sent["max_layer"] >= 4 and sent["rbe"] >= 28.0))) else (
            2 if (rnd >= 4 or early_pink_pressure) else 1
        )
        if not jugg_in_progress and (len(trips) + len(smfcs)) < target_early_trips:
            upg_cand = [d for d in darts if d["p1"] == 0 and d["p2"] < 3]
            if upg_cand:
                d = max(upg_cand, key=lambda x: (x["p2"], -x["slot"]))
                if self._ptr_legal(pm_row, ACT_UPGRADE_P2, d["slot"]):
                    return (ACT_UPGRADE_P2, d["slot"], 0)
                return (ACT_WAIT1, 0, 0)
            elif total_towers < NUM_TOWER_SLOTS:
                if tm_row[ACT_PLACE_DART]:
                    # Place 2nd Trip Dart in exit cleanup zone (`dart_trip_exit`), others on `dart_trip`
                    has_exit_trip = any(d["sent_frac"] >= 0.75 for d in non_jugg_darts)
                    role_t = "dart_trip_exit" if not has_exit_trip else "dart_trip"
                    cand = self._first_legal_cand(cand_bits[0], role_t)
                    if cand is not None:
                        return (ACT_PLACE_DART, cand, 0)
                return (ACT_WAIT1, 0, 0)

        # 3c. Proactive R8-R9 Lead defense: Jugg #1 on top `dart_jugg` oracle spot (4-0 before R10 Leads!)
        need_jugg1 = (rnd >= 8 or sent["has_lead"] or ai["max_layer"] >= 7) and len(juggs_t4) < 1
        if need_jugg1:
            j_prog = [d for d in darts if d["p2"] <= 2 and d["p1"] < 4]
            if j_prog:
                j = max(j_prog, key=lambda x: (x["p1"], x["p2"], -x["slot"]))
                if self._ptr_legal(pm_row, ACT_UPGRADE_P1, j["slot"]):
                    return (ACT_UPGRADE_P1, j["slot"], 0)
                if (sent["has_lead"] or ai["max_layer"] >= 7) and farms:
                    cheapest_farm = min(farms, key=lambda x: (x["p1"], x["p2"], x["slot"]))
                    if self._ptr_legal(pm_row, ACT_SELL, cheapest_farm["slot"]):
                        return (ACT_SELL, cheapest_farm["slot"], 0)
                return (ACT_WAIT1, 0, 0)
            elif total_towers < NUM_TOWER_SLOTS:
                if tm_row[ACT_PLACE_DART]:
                    cand = self._first_legal_cand(cand_bits[0], "dart_jugg")
                    if cand is not None:
                        return (ACT_PLACE_DART, cand, 0)
                return (ACT_WAIT1, 0, 0)

        # Crosspath Juggernauts to 4-2 (Sharp + Razor Sharp = 100 pierce)
        for j in juggs_t4:
            if j["p2"] < 2:
                if self._ptr_legal(pm_row, ACT_UPGRADE_P2, j["slot"]):
                    return (ACT_UPGRADE_P2, j["slot"], 0)
                if r13_zebra_rush and farms:
                    cheapest_farm = min(farms, key=lambda x: (x["p1"], x["p2"], x["slot"]))
                    if self._ptr_legal(pm_row, ACT_SELL, cheapest_farm["slot"]):
                        return (ACT_SELL, cheapest_farm["slot"], 0)
                if heavy_rush or lead_pressure:
                    return (ACT_WAIT1, 0, 0)

        # 3d. R12 Camo detection on Trip Darts (2-3)
        if rnd >= 12 or sent["has_camo"] or ai["has_camo"]:
            for d in trips + smfcs:
                if d["p1"] < 2:
                    if self._ptr_legal(pm_row, ACT_UPGRADE_P1, d["slot"]):
                        return (ACT_UPGRADE_P1, d["slot"], 0)
                    if sent["has_camo"] or rnd >= 12:
                        return (ACT_WAIT1, 0, 0)

        # 3e. Jugg #2 on Sent-Exit spot (`dart_jugg_exit`, sent_frac >= 0.65) + Early Pineapple / ODS Ace!
        # Fix Root Cause #1: second Jugg covers the exit zone so no Lead/Zebra slips past bottom-loop Jugg #1!
        need_jugg2 = (
            lead_pressure
            or heavy_rush
            or (rnd >= 13 and n_plant_plus >= 2)
        ) and len(juggs_t4) < 2
        if need_jugg2:
            # Prefer finishing an already-placed exit-zone or Path-1 dart before placing a new one
            j_prog = [d for d in darts if d["p2"] <= 2 and d["p1"] < 4 and (d["is_exit"] or d["p1"] >= 1)]
            if j_prog:
                j = max(j_prog, key=lambda x: (int(x["is_exit"]), x["p1"], x["p2"], -x["slot"]))
                if self._ptr_legal(pm_row, ACT_UPGRADE_P1, j["slot"]):
                    return (ACT_UPGRADE_P1, j["slot"], 0)
                # Bug-4 fix: sell cheapest Farm during genuine R13 Zebra/Rainbow rush to finish Jugg #2!
                if r13_zebra_rush and farms:
                    cheapest_farm = min(farms, key=lambda x: (x["p1"], x["p2"], x["slot"]))
                    if self._ptr_legal(pm_row, ACT_SELL, cheapest_farm["slot"]):
                        return (ACT_SELL, cheapest_farm["slot"], 0)
                if heavy_rush or lead_pressure or rnd >= 13:
                    return (ACT_WAIT1, 0, 0)
            elif total_towers < NUM_TOWER_SLOTS:
                if tm_row[ACT_PLACE_DART]:
                    cand = self._first_legal_cand(cand_bits[0], "dart_jugg_exit")
                    if cand is not None:
                        return (ACT_PLACE_DART, cand, 0)
                if r13_zebra_rush and farms and cash < DART_BASE:
                    cheapest_farm = min(farms, key=lambda x: (x["p1"], x["p2"], x["slot"]))
                    if self._ptr_legal(pm_row, ACT_SELL, cheapest_farm["slot"]):
                        return (ACT_SELL, cheapest_farm["slot"], 0)
                if heavy_rush or lead_pressure or rnd >= 13:
                    return (ACT_WAIT1, 0, 0)

        # Fix Root Cause #2b: Build 0-1 Pineapple Ace early (R11-R13 when lead_pressure/heavy_rush) -> 1-3 ODS Ace!
        need_pineapple_ace = (
            (rnd >= 11 and lead_pressure and len(juggs_t4) >= 2)
            or heavy_rush
            or (rnd >= 14 and n_plant_plus >= 2)
            or total_moab_hp > 0.0
        ) and len(aces) == 0
        if need_pineapple_ace and total_towers < NUM_TOWER_SLOTS:
            if tm_row[ACT_PLACE_ACE]:
                cand = self._first_legal_cand(cand_bits[2], "ace_ods")
                if cand is not None:
                    return (ACT_PLACE_ACE, cand, 0)
            if r13_zebra_rush and farms and cash < ACE_BASE:
                cheapest_farm = min(farms, key=lambda x: (x["p1"], x["p2"], x["slot"]))
                if self._ptr_legal(pm_row, ACT_SELL, cheapest_farm["slot"]):
                    return (ACT_SELL, cheapest_farm["slot"], 0)
            if (lead_pressure and len(juggs_t4) >= 2) or heavy_rush or rnd >= 15:
                return (ACT_WAIT1, 0, 0)

        # Immediately upgrade any 0-0 Ace to 0-1 Pineapple Present ($200 -> 40-pierce Lead-popping bombs!)
        for a in aces:
            if a["p2"] == 0:
                if self._ptr_legal(pm_row, ACT_UPGRADE_P2, a["slot"]):
                    return (ACT_UPGRADE_P2, a["slot"], 0)
                return (ACT_WAIT1, 0, 0)

        # 3f. Fix Root Cause #3: Proactive R17-R18 MOAB/FC-Ceramic Defense -> 2-4 SMFC + 7 non-Jugg Darts!
        # Placed BEFORE `need_ods` at R17+ so ODS never steals cash from R17-R18 SMFC!
        need_smfc = (
            rnd >= 17
            or total_moab_hp > 50.0
            or (sent["max_layer"] >= 10 and sent["rbe"] >= 150.0)
        ) and len(smfcs) < 1
        if need_smfc:
            if trips:
                # Prefer non-exit Trip Dart for SMFC so exit-cleanup Trip Darts stay permanently on board!
                best_t = max(trips, key=lambda d: (int(not d["is_exit"]), d["p1"], -d["slot"]))
                if self._ptr_legal(pm_row, ACT_UPGRADE_P2, best_t["slot"]):
                    return (ACT_UPGRADE_P2, best_t["slot"], 0)
                if total_moab_hp > 50.0 or (rnd >= 17 and n_plant_plus >= 2) or rnd >= 18:
                    return (ACT_WAIT1, 0, 0)
            elif total_towers < NUM_TOWER_SLOTS and tm_row[ACT_PLACE_DART]:
                cand = self._first_legal_cand(cand_bits[0], "dart_smfc")
                if cand is not None:
                    return (ACT_PLACE_DART, cand, 0)

        # Populate up to 7 non-Jugg Darts (1 SMFC + 6 cheap support Darts) once SMFC is on board!
        if len(smfcs) >= 1 and len(non_jugg_darts) < 7 and total_towers < 21:
            if tm_row[ACT_PLACE_DART]:
                cand = self._first_legal_cand(cand_bits[0], "dart_smfc")
                if cand is not None:
                    return (ACT_PLACE_DART, cand, 0)
            if rnd >= 17 and cash < DART_BASE:
                return (ACT_WAIT1, 0, 0)

        # Always maintain 2 backup 0-3/2-3 Trip Darts at R17-R19 (keeps R19 FC-Ceramic/Zebra defense solid
        # between SMFC cycles!), and at least 1 backup at R20+ for instant $768 SMFC resell-rebuy!
        min_backup_trips = 2 if rnd <= 19 else 1
        if len(smfcs) >= 1 and len(trips) < min_backup_trips:
            sup_cands = [d for d in non_jugg_darts if d["p2"] < 3]
            if sup_cands:
                d = max(sup_cands, key=lambda x: (x["p2"], x["p1"], -x["slot"]))
                if self._ptr_legal(pm_row, ACT_UPGRADE_P2, d["slot"]):
                    return (ACT_UPGRADE_P2, d["slot"], 0)

        # Proactive 3rd Trip Dart (2nd exit-zone cleanup Dart!) by R11 under Lead/Zebra/Regrow pressure!
        # Costs only $1,235 (vs $3,300 ODS) and stops R13-R16 Zebra/Lead-child/Regrow leaks dead in their tracks!
        need_trip3 = (
            rnd >= 11
            and len(juggs_t4) >= 2
            and (lead_pressure or heavy_rush or sent["rbe"] >= 80.0)
            and (len(trips) + len(smfcs)) < 3
            and total_towers < NUM_TOWER_SLOTS
        )
        if need_trip3:
            upg_cand = [d for d in non_jugg_darts if d["p2"] < 3]
            if upg_cand:
                d = max(upg_cand, key=lambda x: (x["p2"], -x["slot"]))
                if self._ptr_legal(pm_row, ACT_UPGRADE_P2, d["slot"]):
                    return (ACT_UPGRADE_P2, d["slot"], 0)
                if r13_zebra_rush and farms:
                    cheapest_farm = min(farms, key=lambda x: (x["p1"], x["p2"], x["slot"]))
                    if self._ptr_legal(pm_row, ACT_SELL, cheapest_farm["slot"]):
                        return (ACT_SELL, cheapest_farm["slot"], 0)
                return (ACT_WAIT1, 0, 0)
            elif tm_row[ACT_PLACE_DART]:
                n_exit_trips = sum(1 for d in non_jugg_darts if d["sent_frac"] >= 0.75)
                role_t = "dart_trip_exit" if n_exit_trips < 2 else "dart_trip"
                cand = self._first_legal_cand(cand_bits[0], role_t)
                if cand is not None:
                    return (ACT_PLACE_DART, cand, 0)
                return (ACT_WAIT1, 0, 0)
            elif r13_zebra_rush and farms and cash < DART_BASE:
                cheapest_farm = min(farms, key=lambda x: (x["p1"], x["p2"], x["slot"]))
                if self._ptr_legal(pm_row, ACT_SELL, cheapest_farm["slot"]):
                    return (ACT_SELL, cheapest_farm["slot"], 0)

        # Reactive 4th Trip Dart at R13-R16 under heavy Zebra/Rainbow/Lead pressure while waiting for $3.3k ODS!
        # (During a live R13 Zebra rush when an Ace is already placed, finish 1-3 ODS first before buying a 4th Trip Dart.)
        need_trip4 = (
            rnd >= 13
            and rnd <= 16
            and len(juggs_t4) >= 2
            and len(ods_aces) == 0
            and not (r13_zebra_rush and len(aces) > 0)
            and (
                (sent["max_layer"] >= 8 and sent["rbe"] >= 140.0)
                or (sent["has_lead"] and sent["rbe"] >= 130.0 and sent["max_frac"] >= 0.55)
                or heavy_rush
            )
            and (len(trips) + len(smfcs)) < 4
            and total_towers < NUM_TOWER_SLOTS
        )
        if need_trip4:
            upg_cand = [d for d in non_jugg_darts if d["p2"] < 3]
            if upg_cand:
                d = max(upg_cand, key=lambda x: (x["p2"], -x["slot"]))
                if self._ptr_legal(pm_row, ACT_UPGRADE_P2, d["slot"]):
                    return (ACT_UPGRADE_P2, d["slot"], 0)
                if r13_zebra_rush and farms:
                    cheapest_farm = min(farms, key=lambda x: (x["p1"], x["p2"], x["slot"]))
                    if self._ptr_legal(pm_row, ACT_SELL, cheapest_farm["slot"]):
                        return (ACT_SELL, cheapest_farm["slot"], 0)
                return (ACT_WAIT1, 0, 0)
            elif tm_row[ACT_PLACE_DART]:
                cand = self._first_legal_cand(cand_bits[0], "dart_trip_exit")
                if cand is not None:
                    return (ACT_PLACE_DART, cand, 0)
                return (ACT_WAIT1, 0, 0)
            elif r13_zebra_rush and farms and cash < DART_BASE:
                cheapest_farm = min(farms, key=lambda x: (x["p1"], x["p2"], x["slot"]))
                if self._ptr_legal(pm_row, ACT_SELL, cheapest_farm["slot"]):
                    return (ACT_SELL, cheapest_farm["slot"], 0)

        # Upgrade Ace to 1-3 ODS (by R13-R16 for Lead/Rainbow cleanup & instant GZ platform, OR at R18+ once SMFC is up!)
        need_ods = (
            (rnd <= 16 and (lead_pressure or heavy_rush) and n_plant_plus >= 2 and rnd >= 13)
            or (rnd <= 16 and rnd >= 14 and n_plant_plus >= 3)
            or (len(smfcs) >= 1 and rnd >= 18)
            or (heavy_rush and rnd <= 16)
        ) and (len(ods_aces) + len(gz_aces)) < 1
        if need_ods:
            low_aces = [a for a in aces if a["p2"] < 3]
            if low_aces:
                a = max(low_aces, key=lambda x: (x["p2"], -x["slot"]))
                if self._ptr_legal(pm_row, ACT_UPGRADE_P2, a["slot"]):
                    return (ACT_UPGRADE_P2, a["slot"], 0)
                if r13_zebra_rush and farms:
                    cheapest_farm = min(farms, key=lambda x: (x["p1"], x["p2"], x["slot"]))
                    if self._ptr_legal(pm_row, ACT_SELL, cheapest_farm["slot"]):
                        return (ACT_SELL, cheapest_farm["slot"], 0)
                if (
                    heavy_rush
                    or (rnd >= 13 and rnd <= 16 and (lead_pressure or n_plant_plus >= 3))
                    or (len(smfcs) >= 1 and rnd >= 18 and rnd < self.close_round)
                    or (rnd >= 21 and self.mode != "outscale")
                ):
                    return (ACT_WAIT1, 0, 0)
            elif total_towers < NUM_TOWER_SLOTS:
                if tm_row[ACT_PLACE_ACE]:
                    cand = self._first_legal_cand(cand_bits[2], "ace_ods")
                    if cand is not None:
                        return (ACT_PLACE_ACE, cand, 0)
                if r13_zebra_rush and farms and cash < ACE_BASE:
                    cheapest_farm = min(farms, key=lambda x: (x["p1"], x["p2"], x["slot"]))
                    if self._ptr_legal(pm_row, ACT_SELL, cheapest_farm["slot"]):
                        return (ACT_SELL, cheapest_farm["slot"], 0)
                if (
                    heavy_rush
                    or (rnd >= 13 and rnd <= 16 and (lead_pressure or n_plant_plus >= 3))
                    or (rnd >= 21 and self.mode != "outscale")
                ):
                    return (ACT_WAIT1, 0, 0)

        # Crosspath ODS Ace to 1-3 (Rapid Fire = +43% attack speed!)
        for a in ods_aces:
            if a["p1"] < 1 and (rnd <= 16 or len(smfcs) >= 1):
                if self._ptr_legal(pm_row, ACT_UPGRADE_P1, a["slot"]):
                    return (ACT_UPGRADE_P1, a["slot"], 0)
                if heavy_rush or (rnd >= 13 and rnd <= 16):
                    return (ACT_WAIT1, 0, 0)

        # Upgrade support darts to 2-0 (Camo + +66 range during SMFC!) proactively by R20+ so R25 Camo Ceramics
        # get shredded by all 7 Super Monkeys, then 2-3 once BRFs are rolling!
        if len(smfcs) >= 1:
            if rnd >= 20 or n_brf >= 1 or sent["has_camo"] or ai["has_camo"]:
                for d in non_jugg_darts:
                    if d["p1"] < 2:
                        if self._ptr_legal(pm_row, ACT_UPGRADE_P1, d["slot"]):
                            return (ACT_UPGRADE_P1, d["slot"], 0)
            if n_brf >= 2:
                for d in non_jugg_darts:
                    if d["p2"] < 3:
                        if self._ptr_legal(pm_row, ACT_UPGRADE_P2, d["slot"]):
                            return (ACT_UPGRADE_P2, d["slot"], 0)

        # Prioritize upgrading 3-0 Republics -> 4-0 BRFs ($12.5k -> $5.4k/r!) BEFORE proactive (non-emergency) GZs!
        if farms_30 and n_brf < 4 and not extreme_rush and not (self.mode == "outscale" and rnd >= self.close_round):
            if self._ptr_legal(pm_row, ACT_UPGRADE_P1, farms_30[0]["slot"]):
                return (ACT_UPGRADE_P1, farms_30[0]["slot"], 0)

        # Late-game (R22+): maintain proactive GZs once BRFs are rolling (or R24+ in GM/Mirror so R25 Camo Ceramics die!)
        target_gz = 3 if rnd >= 27 else (2 if rnd >= 24 else (1 if rnd >= 22 else 0))
        if len(gz_aces) < target_gz and (n_brf >= 1 or rnd >= 24):
            non_gz = [a for a in aces if a["p2"] < 4]
            if non_gz:
                a = max(non_gz, key=lambda x: (x["p2"], -x["slot"]))
                if self._ptr_legal(pm_row, ACT_UPGRADE_P2, a["slot"]):
                    return (ACT_UPGRADE_P2, a["slot"], 0)
                if total_moab_hp >= 550.0 or rnd >= 26:
                    return (ACT_WAIT1, 0, 0)
            elif total_towers < 22 and tm_row[ACT_PLACE_ACE]:
                cand = self._first_legal_cand(cand_bits[2], "ace_ods")
                if cand is not None:
                    return (ACT_PLACE_ACE, cand, 0)

        # =====================================================================
        # PRIORITY 4: REAL UPGRADED FARMING (2-0 -> 3-0 -> 4-2 BRFs!)
        # =====================================================================
        max_farms_cap = 7 if rnd >= 22 else (5 if rnd >= 15 else 4)

        # 4a. Immediately crosspath any 4-0 BRF to 4-2 Valuable Bananas ($5400/r, 2.2r ROI!)
        if farms_40:
            f = max(farms_40, key=lambda x: (x["p2"], -x["slot"]))
            if self._ptr_legal(pm_row, ACT_UPGRADE_P2, f["slot"]):
                return (ACT_UPGRADE_P2, f["slot"], 0)
            if not heavy_rush:
                return (ACT_WAIT1, 0, 0)

        # 4b. Never leave 0-0 or 1-0 farms un-upgraded! Always finish 0-0 -> 1-0 -> 2-0 Plantation first!
        # (Unless we're actively closing out at R20+ in outscale mode!)
        if farms_00 and not (self.mode == "outscale" and rnd >= self.close_round and len(smfcs) >= 1):
            f = farms_00[0]
            if self._ptr_legal(pm_row, ACT_UPGRADE_P1, f["slot"]):
                return (ACT_UPGRADE_P1, f["slot"], 0)
            return (ACT_WAIT1, 0, 0)
        if farms_10 and not (self.mode == "outscale" and rnd >= self.close_round and len(smfcs) >= 1):
            f = farms_10[0]
            if self._ptr_legal(pm_row, ACT_UPGRADE_P1, f["slot"]):
                return (ACT_UPGRADE_P1, f["slot"], 0)
            return (ACT_WAIT1, 0, 0)

        # Check whether we're ready to close out an outscaled neural opponent (R20+)
        ready_to_close = (
            self.mode == "outscale"
            and rnd >= self.close_round
            and not extreme_rush
            and len(smfcs) >= 1
        )

        # 4c. Scale into 3 Plantations (2-0) first, then immediately upgrade to 3-0 Republics ($3200 -> +$480/r beats 4th 2-0!)
        # Never place a brand-new 0-0 Farm at R19+ in outscale mode (save cash for R20 BFB/FC-MOAB closeout!)
        target_plantations = 3 if self.mode == "outscale" else (4 if rnd >= 10 else 3)
        if (
            len(farms) < target_plantations
            and total_towers < 20
            and not heavy_rush
            and not ready_to_close
            and not (self.mode == "outscale" and rnd >= 19)
        ):
            if tm_row[ACT_PLACE_FARM]:
                cand = self._first_legal_cand(cand_bits[1], "farm_pack")
                if cand is not None:
                    return (ACT_PLACE_FARM, cand, 0)
            return (ACT_WAIT1, 0, 0)

        # 4d. Upgrade 2-0 Plantations -> 3-0 Republics ($3200 -> $900/r)
        if farms_20 and not heavy_rush and not ready_to_close:
            f = farms_20[0]
            if self._ptr_legal(pm_row, ACT_UPGRADE_P1, f["slot"]):
                return (ACT_UPGRADE_P1, f["slot"], 0)
            if rnd < self.close_round or n_brf < 1:
                return (ACT_WAIT1, 0, 0)

        # 4e. Upgrade 3-0 Republics -> 4-0 BRFs ($12500 -> $3600/r, then $5400/r at 4-2!)
        if farms_30 and not heavy_rush and not ready_to_close:
            f = farms_30[0]
            if self._ptr_legal(pm_row, ACT_UPGRADE_P1, f["slot"]):
                return (ACT_UPGRADE_P1, f["slot"], 0)
            if rnd < self.close_round or n_brf < 2:
                return (ACT_WAIT1, 0, 0)

        # 4f. Add more Farms (up to max_farms_cap) once all existing farms are 4-2 BRFs!
        if len(farms) < max_farms_cap and total_towers < 19 and not heavy_rush and not ready_to_close and rnd < 30:
            if tm_row[ACT_PLACE_FARM]:
                cand = self._first_legal_cand(cand_bits[1], "farm_pack")
                if cand is not None:
                    return (ACT_PLACE_FARM, cand, 0)

        # =====================================================================
        # PRIORITY 5: LATE-GAME CLOSING OFFENSE (Mode-dependent)
        # =====================================================================
        if self.mode == "outscale" and rnd >= self.close_round and not extreme_rush:
            # Keep emergency SMFC-resell ($1k) or GZ liquidity, and send authentic R20-R22 BFB/MOAB/ZOMG punishers!
            farm_sell = sum(f["sell_val"] for f in farms)
            have_smfc_cycle = (len(ready_smfc) >= 1) or (len(cd_smfc) >= 1 and len(trips) >= 1)
            gz_need = 0.0 if (ready_gz or have_smfc_cycle) else (17500.0 if ods_aces else 22000.0)
            spendable = max(0.0, (cash + farm_sell) - gz_need)
            avail = min(cash, spendable)
            # Keep $1,000 cash buffer when SMFC is on cooldown so instant $768 SMFC resell-rebuy stays armed!
            if not ready_smfc and not smfc_active_now and cd_smfc and trips:
                avail = max(0.0, avail - 1000.0)

            if tm_row[ACT_BLOON_BOOST] and not bb_active and rnd >= self.close_round and avail >= 1500.0:
                return (ACT_BLOON_BOOST, 0, 0)

            if rnd >= 22:
                if avail >= 10000.0 and tm_row[ACT_SEND_FC_ZOMG]:
                    return (ACT_SEND_FC_ZOMG, 0, 0)
                if avail >= 9000.0 and tm_row[ACT_SEND_ZOMG]:
                    return (ACT_SEND_ZOMG, 0, 0)
                if avail >= 2500.0 and tm_row[ACT_SEND_FC_BFB]:
                    return (ACT_SEND_FC_BFB, 0, 0)
                if avail >= 1500.0 and tm_row[ACT_SEND_FC_MOAB]:
                    return (ACT_SEND_FC_MOAB, 0, 0)
            else:
                # R20-21: Bloon-Boosted Fast-Cooldown MOABs (1.0x speed = 4x faster than 0.25x BFB, 1.0s cd!)
                # One-shots neural opponents with 0-0 Farm economies in ~9s instead of waiting 35s for a slow BFB!
                if avail >= 1500.0 and tm_row[ACT_SEND_FC_MOAB]:
                    return (ACT_SEND_FC_MOAB, 0, 0)
                if avail >= 2500.0 and tm_row[ACT_SEND_BFB]:
                    return (ACT_SEND_BFB, 0, 0)
                if avail >= 1500.0 and tm_row[ACT_SEND_MOAB]:
                    return (ACT_SEND_MOAB, 0, 0)
            if tm_row[ACT_BLOON_BOOST] and not bb_active and rnd >= self.close_round and avail >= 1200.0:
                return (ACT_BLOON_BOOST, 0, 0)
            # If we're waiting for liquidity / cash to rush, keep upgrading Farms so income skyrockets!
            if farms_20 and self._ptr_legal(pm_row, ACT_UPGRADE_P1, farms_20[0]["slot"]):
                return (ACT_UPGRADE_P1, farms_20[0]["slot"], 0)
            if farms_30 and self._ptr_legal(pm_row, ACT_UPGRADE_P1, farms_30[0]["slot"]):
                return (ACT_UPGRADE_P1, farms_30[0]["slot"], 0)

        elif self.mode == "endurance_gm" and rnd >= 30 and not extreme_rush:
            if cash >= 25000.0 and tm_row[ACT_SEND_FC_ZOMG]:
                return (ACT_SEND_FC_ZOMG, 0, 0)
            if cash >= 20000.0 and tm_row[ACT_SEND_ZOMG]:
                return (ACT_SEND_ZOMG, 0, 0)

        # In R26+ endurance, dump excess cash into extra ready GZs (up to 4) or 2-3 Trip Darts
        if rnd >= 26 and cash >= 25000.0 and total_towers < 23:
            non_gz = [a for a in aces if a["p2"] < 4]
            if non_gz:
                a = max(non_gz, key=lambda x: (x["p2"], -x["slot"]))
                if self._ptr_legal(pm_row, ACT_UPGRADE_P2, a["slot"]):
                    return (ACT_UPGRADE_P2, a["slot"], 0)
            elif len(gz_aces) < 4 and tm_row[ACT_PLACE_ACE]:
                cand = self._first_legal_cand(cand_bits[2], "ace_ods")
                if cand is not None:
                    return (ACT_PLACE_ACE, cand, 0)

        return (ACT_WAIT1, 0, 0)


def _bf16_u16_to_f32(arr_u16: np.ndarray) -> np.ndarray:
    """Fast vectorized uint16 bf16 -> float32 conversion on CPU."""
    return (arr_u16.astype(np.uint32) << 16).view(np.float32)


class MatchTelemetry:
    def __init__(self, batch_size: int) -> None:
        self.batch_size = batch_size
        self.reset_batch()
        self.wins = 0
        self.draws = 0
        self.losses = 0
        self.rounds: List[int] = []
        self.upg_farm_p1_list: List[int] = []
        self.max_plant_list: List[int] = []
        self.max_repub_list: List[int] = []
        self.max_brf_list: List[int] = []
        self.max_42_brf_list: List[int] = []
        self.gz_acts_list: List[int] = []
        self.smfc_acts_list: List[int] = []
        self.tb_uses_list: List[int] = []
        self.spikes_uses_list: List[int] = []
        self.nw_own: Dict[int, List[float]] = {12: [], 15: [], 18: [], 22: []}
        self.nw_opp: Dict[int, List[float]] = {12: [], 15: [], 18: [], 22: []}
        self.losses_forensics: List[Dict[str, Any]] = []

    def reset_batch(self) -> None:
        b = self.batch_size
        self.upg_farm_p1 = np.zeros(b, dtype=np.int32)
        self.max_plant = np.zeros(b, dtype=np.int32)
        self.max_repub = np.zeros(b, dtype=np.int32)
        self.max_brf = np.zeros(b, dtype=np.int32)
        self.max_42_brf = np.zeros(b, dtype=np.int32)
        self.gz_acts = np.zeros(b, dtype=np.int32)
        self.smfc_acts = np.zeros(b, dtype=np.int32)
        self.tb_uses = np.zeros(b, dtype=np.int32)
        self.spikes_uses = np.zeros(b, dtype=np.int32)
        self.nw_recorded = {r: np.zeros(b, dtype=bool) for r in (12, 15, 18, 22)}

    def record_step(self, i: int, obs_f32: np.ndarray, act: int, arg1: int) -> None:
        rnd = int(round(float(obs_f32[0]) * 40.0))
        # Count farm tiers on board
        n_plant = n_repub = n_brf = n_42 = 0
        for s in range(NUM_TOWER_SLOTS):
            base = OWN_TOWERS_START + s * TOWER_FEAT_DIM
            if obs_f32[base] > 0.5 and obs_f32[base + 2] > 0.5:
                p1 = int(round(float(obs_f32[base + 6]) * 4.0))
                p2 = int(round(float(obs_f32[base + 7]) * 4.0))
                if p1 >= 2:
                    n_plant += 1
                if p1 >= 3:
                    n_repub += 1
                if p1 >= 4:
                    n_brf += 1
                    if p2 >= 2:
                        n_42 += 1
        if n_plant > self.max_plant[i]:
            self.max_plant[i] = n_plant
        if n_repub > self.max_repub[i]:
            self.max_repub[i] = n_repub
        if n_brf > self.max_brf[i]:
            self.max_brf[i] = n_brf
        if n_42 > self.max_42_brf[i]:
            self.max_42_brf[i] = n_42

        # Track key action executions
        if act == ACT_UPGRADE_P1:
            base = OWN_TOWERS_START + arg1 * TOWER_FEAT_DIM
            if obs_f32[base] > 0.5 and obs_f32[base + 2] > 0.5:
                self.upg_farm_p1[i] += 1
        elif act == ACT_ABILITY:
            base = OWN_TOWERS_START + arg1 * TOWER_FEAT_DIM
            if obs_f32[base] > 0.5:
                if obs_f32[base + 3] > 0.5:
                    self.gz_acts[i] += 1
                elif obs_f32[base + 1] > 0.5:
                    self.smfc_acts[i] += 1
        elif act == ACT_TOWER_BOOST:
            self.tb_uses[i] += 1
        elif act in (ACT_SPIKES_SENT_EXIT, ACT_SPIKES_AI_EXIT):
            self.spikes_uses[i] += 1

        # Net worth snapshots at R12, R15, R18, R22
        for mr in (12, 15, 18, 22):
            if rnd >= mr and not self.nw_recorded[mr][i]:
                self.nw_recorded[mr][i] = True
                _, _, nw0 = compute_net_worth_from_obs(obs_f32, own=True)
                _, _, nw1 = compute_net_worth_from_obs(obs_f32, own=False)
                self.nw_own[mr].append(nw0)
                self.nw_opp[mr].append(nw1)

    def record_done(self, i: int, outcome: int, final_round: int, pre_death_obs: np.ndarray) -> None:
        self.rounds.append(int(final_round))
        self.upg_farm_p1_list.append(int(self.upg_farm_p1[i]))
        self.max_plant_list.append(int(self.max_plant[i]))
        self.max_repub_list.append(int(self.max_repub[i]))
        self.max_brf_list.append(int(self.max_brf[i]))
        self.max_42_brf_list.append(int(self.max_42_brf[i]))
        self.gz_acts_list.append(int(self.gz_acts[i]))
        self.smfc_acts_list.append(int(self.smfc_acts[i]))
        self.tb_uses_list.append(int(self.tb_uses[i]))
        self.spikes_uses_list.append(int(self.spikes_uses[i]))

        if outcome > 0:
            self.wins += 1
        elif outcome < 0:
            self.losses += 1
            cash, sellable, nw = compute_net_worth_from_obs(pre_death_obs, own=True)
            ai = decode_bloon_hist(pre_death_obs[AI_HIST_START : AI_HIST_START + 96])
            sent = decode_bloon_hist(pre_death_obs[SENT_HIST_START : SENT_HIST_START + 96])
            # Count towers at death
            n_trip = n_jugg = n_smfc = n_ods = n_gz = n_farm = 0
            for s in range(NUM_TOWER_SLOTS):
                b = OWN_TOWERS_START + s * TOWER_FEAT_DIM
                if pre_death_obs[b] <= 0.5:
                    continue
                p1 = int(round(float(pre_death_obs[b + 6]) * 4.0))
                p2 = int(round(float(pre_death_obs[b + 7]) * 4.0))
                if pre_death_obs[b + 1] > 0.5:
                    if p1 >= 3:
                        n_jugg += 1
                    elif p2 >= 4:
                        n_smfc += 1
                    elif p2 == 3:
                        n_trip += 1
                elif pre_death_obs[b + 2] > 0.5:
                    n_farm += 1
                elif pre_death_obs[b + 3] > 0.5:
                    if p2 >= 4:
                        n_gz += 1
                    elif p2 == 3:
                        n_ods += 1
            self.losses_forensics.append({
                "round": int(final_round),
                "cash": round(cash, 1),
                "sellable": round(sellable, 1),
                "net_worth": round(nw, 1),
                "sent_rbe": round(sent["rbe"], 1),
                "sent_max_layer": BLOON_NAMES[sent["max_layer"]] if 0 <= sent["max_layer"] < len(BLOON_NAMES) else "None",
                "sent_camo": sent["has_camo"],
                "sent_regrow": sent["has_regrow"],
                "sent_moab_hp": round(sent["moab_hp"], 1),
                "ai_rbe": round(ai["rbe"], 1),
                "ai_max_layer": BLOON_NAMES[ai["max_layer"]] if 0 <= ai["max_layer"] < len(BLOON_NAMES) else "None",
                "ai_moab_hp": round(ai["moab_hp"], 1),
                "towers": {
                    "trip": n_trip, "jugg": n_jugg, "smfc": n_smfc,
                    "ods": n_ods, "gz": n_gz, "farm": n_farm,
                },
            })
        else:
            self.draws += 1

    def summarize(self) -> Dict[str, Any]:
        comp = self.wins + self.draws + self.losses
        wr, lo, hi = wilson_ci(self.wins + 0.5 * self.draws, comp)
        r_arr = np.asarray(self.rounds, dtype=np.float64) if self.rounds else np.zeros(1)

        def _m(lst: List[int]) -> float:
            return round(float(np.mean(lst)), 2) if lst else 0.0

        nw_summary: Dict[str, Any] = {}
        for mr in (12, 15, 18, 22):
            own_l = self.nw_own[mr]
            opp_l = self.nw_opp[mr]
            if own_l:
                nw_summary[f"R{mr}"] = {
                    "n": len(own_l),
                    "dfa_nw_mean": round(float(np.mean(own_l)), 0),
                    "opp_nw_mean": round(float(np.mean(opp_l)), 0),
                    "diff_mean": round(float(np.mean(own_l) - np.mean(opp_l)), 0),
                }
            else:
                nw_summary[f"R{mr}"] = {"n": 0, "dfa_nw_mean": 0, "opp_nw_mean": 0, "diff_mean": 0}

        # Loss forensics aggregation
        death_round_hist = dict(sorted(collections.Counter(x["round"] for x in self.losses_forensics).items()))
        sent_layer_hist = dict(collections.Counter(x["sent_max_layer"] for x in self.losses_forensics).most_common())
        ai_layer_hist = dict(collections.Counter(x["ai_max_layer"] for x in self.losses_forensics).most_common())
        loss_summary: Dict[str, Any] = {
            "n_losses": len(self.losses_forensics),
            "death_round_hist": death_round_hist,
            "sent_max_layer_hist": sent_layer_hist,
            "ai_max_layer_hist": ai_layer_hist,
            "sent_camo_pct": round(100.0 * sum(1 for x in self.losses_forensics if x["sent_camo"]) / max(len(self.losses_forensics), 1), 1),
            "sent_regrow_pct": round(100.0 * sum(1 for x in self.losses_forensics if x["sent_regrow"]) / max(len(self.losses_forensics), 1), 1),
            "mean_cash_at_death": round(float(np.mean([x["cash"] for x in self.losses_forensics])), 0) if self.losses_forensics else 0.0,
            "mean_nw_at_death": round(float(np.mean([x["net_worth"] for x in self.losses_forensics])), 0) if self.losses_forensics else 0.0,
            "sample_losses": self.losses_forensics[:5],
        }

        return {
            "completed": int(comp),
            "wins": int(self.wins),
            "draws": int(self.draws),
            "losses": int(self.losses),
            "wr_pct": round(100.0 * wr, 2),
            "ci_lo_pct": round(100.0 * lo, 2),
            "ci_hi_pct": round(100.0 * hi, 2),
            "avg_round": round(float(np.mean(r_arr)), 2),
            "median_round": round(float(np.median(r_arr)), 1),
            "max_round": int(np.max(r_arr)),
            "r18_pct": round(100.0 * float(np.sum(r_arr >= 18.0)) / max(comp, 1), 1),
            "r25_pct": round(100.0 * float(np.sum(r_arr >= 25.0)) / max(comp, 1), 1),
            "r30_pct": round(100.0 * float(np.sum(r_arr >= 30.0)) / max(comp, 1), 1),
            "r35_pct": round(100.0 * float(np.sum(r_arr >= 35.0)) / max(comp, 1), 1),
            "upg_farm_p1": _m(self.upg_farm_p1_list),
            "max_plantation": _m(self.max_plant_list),
            "max_republic": _m(self.max_repub_list),
            "max_brf": _m(self.max_brf_list),
            "max_42_brf": _m(self.max_42_brf_list),
            "gz_acts": _m(self.gz_acts_list),
            "smfc_acts": _m(self.smfc_acts_list),
            "tb_uses": _m(self.tb_uses_list),
            "spikes_uses": _m(self.spikes_uses_list),
            "net_worth": nw_summary,
            "loss_forensics": loss_summary,
        }


def eval_dfa_vs_v4_neural(
    v4_ckpt_path: str,
    data_dir: str,
    map_path: str,
    n_games: int,
    batch_size: int,
    frame_skip: int,
    max_ticks: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    sim_hash_val: str,
    seed: int = 100,
) -> Dict[str, Any]:
    v4_model, v4_ckpt = load_spatial_model(v4_ckpt_path, device, expected_sim_hash=sim_hash_val)
    v4_model = v4_model.to(device=device, dtype=amp_dtype).eval()
    if device.type == "cuda":
        v4_model.gru.flatten_parameters()
    v4_s2r = build_v4_sim2real_mask(V4_OBS_DIM, device, amp_dtype)
    bit_masks_64 = _make_bit_masks_64(device)

    map_paths = [map_path]
    n_p0 = n_games // 2
    n_p1 = n_games - n_p0

    tel_all = MatchTelemetry(batch_size)
    p0_wins = p0_draws = p0_comp = 0
    p1_wins = p1_draws = p1_comp = 0

    for half_idx, (dfa_is_p0, half_n) in enumerate(((True, n_p0), (False, n_p1))):
        eff_batch = max(1, min(batch_size, half_n))
        env_seed = (seed * 1000003 + half_idx * 97 + 13) & 0xFFFFFFFFFFFFFFFF
        env = btdb_env.VecOffsideEnv(
            data_dir, eff_batch, frame_skip, max_ticks, 0, 0.0, False, map_paths, 0, True, False, env_seed
        )
        env.set_wait1_only(True)
        cf_np, cxy_np = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
        role_prio = build_oracle_role_priority(map_path, data_dir, cxy_np[0], cf_np[0])
        ctrl = DFAReferenceController(role_prio, cf_np[0], mode="outscale", close_round=20)

        with torch.no_grad():
            sp_tab = torch.from_numpy(env.map_spatial_table()).to(device, dtype=amp_dtype)
            v4_k_table = v4_model.encode_coarse_table(sp_tab)

        obs0_np = np.empty((eff_batch, V5_OBS_DIM), dtype=np.uint16)
        tm0_np = np.empty((eff_batch, V5_NUM_TYPES), dtype=np.bool_)
        pm0_np = np.empty((eff_batch, V5_NUM_PTR_TYPES), dtype=np.uint32)
        obs1_np = np.empty((eff_batch, V5_OBS_DIM), dtype=np.uint16)
        tm1_np = np.empty((eff_batch, V5_NUM_TYPES), dtype=np.bool_)
        pm1_np = np.empty((eff_batch, V5_NUM_PTR_TYPES), dtype=np.uint32)
        cand0_np = np.empty((eff_batch, 3, 2), dtype=np.uint64)
        cand1_np = np.empty((eff_batch, 3, 2), dtype=np.uint64)
        v4_tm_np = np.empty((eff_batch, SPATIAL_NUM_TYPES), dtype=np.bool_)

        rew_np = np.empty((eff_batch,), dtype=np.float32)
        done_np = np.empty((eff_batch,), dtype=np.float32)
        rnd_np = np.empty((eff_batch,), dtype=np.int32)
        win_np = np.empty((eff_batch,), dtype=np.int32)
        aw0_np = np.ones((eff_batch,), dtype=np.uint8)
        aw1_np = np.ones((eff_batch,), dtype=np.uint8)
        mids_np = np.empty((eff_batch,), dtype=np.int64)

        at_dfa = np.zeros((eff_batch,), dtype=np.int64)
        a1_dfa = np.zeros((eff_batch,), dtype=np.int64)
        a2_dfa = np.zeros((eff_batch,), dtype=np.int64)

        v4_pi = 1 if dfa_is_p0 else 0
        max_steps = (max_ticks // max(frame_skip, 1)) + 16
        remaining = half_n

        with torch.no_grad():
            while remaining > 0:
                take = min(eff_batch, remaining)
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
                h_v4 = v4_model.init_hidden(eff_batch, device, dtype=amp_dtype)
                finished = np.zeros(eff_batch, dtype=bool)
                if take < eff_batch:
                    finished[take:] = True
                tel_all.batch_size = eff_batch
                tel_all.reset_batch()

                for _ in range(max_steps):
                    o_dfa_u16 = obs0_np if dfa_is_p0 else obs1_np
                    tm_dfa = tm0_np if dfa_is_p0 else tm1_np
                    pm_dfa = pm0_np if dfa_is_p0 else pm1_np
                    cb_dfa = cand0_np if dfa_is_p0 else cand1_np
                    o_dfa_f32 = _bf16_u16_to_f32(o_dfa_u16)

                    # DFA Reference Controller decisions
                    for i in range(eff_batch):
                        if finished[i]:
                            at_dfa[i] = ACT_WAIT1
                            a1_dfa[i] = 0
                            a2_dfa[i] = 0
                            continue
                        a, x1, x2 = ctrl.act_single(o_dfa_f32[i], tm_dfa[i], pm_dfa[i], cb_dfa[i])
                        at_dfa[i] = a
                        a1_dfa[i] = x1
                        a2_dfa[i] = x2
                        tel_all.record_step(i, o_dfa_f32[i], a, x1)

                    # v4 Neural Opponent (native v4 policy, sim2real=True)
                    o_v4_u16 = obs1_np if dfa_is_p0 else obs0_np
                    o_v4_priv = torch.from_numpy(o_v4_u16).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
                    o_v4_act = apply_v4_sim2real(o_v4_priv[:, :V4_OBS_DIM], v4_s2r)
                    mi_g = torch.from_numpy(mids_np).to(device, non_blocking=True)
                    env.get_spatial_type_masks_into(v4_pi, v4_tm_np)
                    v4_tm_g = torch.from_numpy(v4_tm_np).to(device, non_blocking=True)
                    at4, ac4, af4, _, _, _, _, _, h_v4, _, _ = act_spatial_batch(
                        v4_model, env, v4_pi, None, o_v4_act, v4_tm_g, None, mi_g,
                        v4_k_table, h_v4, bit_masks_64, greedy=False, amp_dtype=amp_dtype,
                    )

                    if dfa_is_p0:
                        at0, a10, a20 = at_dfa, a1_dfa, a2_dfa
                        at1, a11, a21 = at4, ac4, af4
                    else:
                        at0, a10, a20 = at4, ac4, af4
                        at1, a11, a21 = at_dfa, a1_dfa, a2_dfa

                    env.step_mixed_v4_v5_into_bf16(
                        dfa_is_p0, (not dfa_is_p0),
                        at0, a10, a20,
                        at1, a11, a21,
                        obs0_np, tm0_np, pm0_np,
                        obs1_np, tm1_np, pm1_np,
                        rew_np, done_np, rnd_np, win_np,
                        aw0_np, aw1_np,
                        place_mode="oracle_ptr",
                        cand_bits_p0=cand0_np,
                        cand_bits_p1=cand1_np,
                        map_ids=mids_np,
                    )

                    done_mask = done_np > 0.5
                    if done_mask.any():
                        just_done = done_mask & (~finished)
                        if just_done.any():
                            for i in np.flatnonzero(just_done):
                                finished[i] = True
                                wc = int(win_np[i])
                                dfa_wc = wc if dfa_is_p0 else -wc
                                tel_all.record_done(i, dfa_wc, int(rnd_np[i]), o_dfa_f32[i])
                                if dfa_is_p0:
                                    p0_comp += 1
                                    if dfa_wc > 0:
                                        p0_wins += 1
                                    elif dfa_wc == 0:
                                        p0_draws += 1
                                else:
                                    p1_comp += 1
                                    if dfa_wc > 0:
                                        p1_wins += 1
                                    elif dfa_wc == 0:
                                        p1_draws += 1
                        d_gpu = torch.from_numpy(done_mask).to(device)
                        h_v4[:, d_gpu, :] = 0.0

                    if finished.all():
                        break
                remaining -= take

    summary = tel_all.summarize()
    wr0 = 100.0 * (p0_wins + 0.5 * p0_draws) / max(p0_comp, 1)
    wr1 = 100.0 * (p1_wins + 0.5 * p1_draws) / max(p1_comp, 1)
    summary["p0_wr_pct"] = round(wr0, 2)
    summary["p1_wr_pct"] = round(wr1, 2)
    summary["opponent_update"] = int(v4_ckpt.get("update", -1))
    return summary


def eval_dfa_vs_grandmaster(
    data_dir: str,
    map_path: str,
    n_games: int,
    batch_size: int,
    frame_skip: int,
    max_ticks: int,
    seed: int = 400,
) -> Dict[str, Any]:
    eff_batch = max(1, min(batch_size, n_games))
    env = btdb_env.VecOffsideEnv(
        data_dir, eff_batch, frame_skip, max_ticks, 21, 0.0, False, [map_path], 0, True, False, seed
    )
    env.set_wait1_only(True)
    cf_np, cxy_np = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
    role_prio = build_oracle_role_priority(map_path, data_dir, cxy_np[0], cf_np[0])
    ctrl = DFAReferenceController(role_prio, cf_np[0], mode="endurance_gm", close_round=30)

    obs_np = np.empty((eff_batch, V5_OBS_DIM), dtype=np.uint16)
    tm_np = np.empty((eff_batch, V5_NUM_TYPES), dtype=np.bool_)
    pm_np = np.empty((eff_batch, V5_NUM_PTR_TYPES), dtype=np.uint32)
    cand_np = np.empty((eff_batch, 3, 2), dtype=np.uint64)
    rew_np = np.empty((eff_batch,), dtype=np.float32)
    done_np = np.empty((eff_batch,), dtype=np.float32)
    rnd_np = np.empty((eff_batch,), dtype=np.int32)
    win_np = np.empty((eff_batch,), dtype=np.int32)
    aw_np = np.ones((eff_batch,), dtype=np.uint8)
    dt_np = np.ones((eff_batch,), dtype=np.uint8)
    mids_np = np.empty((eff_batch,), dtype=np.int64)

    at0 = np.zeros((eff_batch,), dtype=np.int64)
    a10 = np.zeros((eff_batch,), dtype=np.int64)
    a20 = np.zeros((eff_batch,), dtype=np.int64)

    tel = MatchTelemetry(eff_batch)
    max_steps = (max_ticks // max(frame_skip, 1)) + 16
    remaining = n_games

    while remaining > 0:
        take = min(eff_batch, remaining)
        env.reset_v5_into_bf16(
            obs_np, tm_np, pm_np,
            place_mode="oracle_ptr",
            cand_bits_p0=cand_np,
            map_ids=mids_np,
        )
        aw_np.fill(1)
        finished = np.zeros(eff_batch, dtype=bool)
        if take < eff_batch:
            finished[take:] = True
        tel.reset_batch()

        for _ in range(max_steps):
            o_f32 = _bf16_u16_to_f32(obs_np)
            for i in range(eff_batch):
                if finished[i]:
                    at0[i] = ACT_WAIT1
                    a10[i] = 0
                    a20[i] = 0
                    continue
                a, x1, x2 = ctrl.act_single(o_f32[i], tm_np[i], pm_np[i], cand_np[i])
                at0[i] = a
                a10[i] = x1
                a20[i] = x2
                tel.record_step(i, o_f32[i], a, x1)

            env.step_v5_into_bf16(
                at0, a10, a20,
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
                    tel.record_done(i, int(win_np[i]), int(rnd_np[i]), o_f32[i])
            if finished.all():
                break
        remaining -= take

    return tel.summarize()


def eval_dfa_self_mirror(
    data_dir: str,
    map_path: str,
    n_games: int,
    batch_size: int,
    frame_skip: int,
    max_ticks: int,
    seed: int = 500,
) -> Dict[str, Any]:
    eff_batch = max(1, min(batch_size, n_games))
    env = btdb_env.VecOffsideEnv(
        data_dir, eff_batch, frame_skip, max_ticks, 0, 0.0, False, [map_path], 0, True, False, seed
    )
    env.set_wait1_only(True)
    cf_np, cxy_np = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
    role_prio = build_oracle_role_priority(map_path, data_dir, cxy_np[0], cf_np[0])
    ctrl = DFAReferenceController(role_prio, cf_np[0], mode="endurance_mirror", close_round=99)

    obs0_np = np.empty((eff_batch, V5_OBS_DIM), dtype=np.uint16)
    tm0_np = np.empty((eff_batch, V5_NUM_TYPES), dtype=np.bool_)
    pm0_np = np.empty((eff_batch, V5_NUM_PTR_TYPES), dtype=np.uint32)
    obs1_np = np.empty((eff_batch, V5_OBS_DIM), dtype=np.uint16)
    tm1_np = np.empty((eff_batch, V5_NUM_TYPES), dtype=np.bool_)
    pm1_np = np.empty((eff_batch, V5_NUM_PTR_TYPES), dtype=np.uint32)
    cand0_np = np.empty((eff_batch, 3, 2), dtype=np.uint64)
    cand1_np = np.empty((eff_batch, 3, 2), dtype=np.uint64)

    rew_np = np.empty((eff_batch,), dtype=np.float32)
    done_np = np.empty((eff_batch,), dtype=np.float32)
    rnd_np = np.empty((eff_batch,), dtype=np.int32)
    win_np = np.empty((eff_batch,), dtype=np.int32)
    aw0_np = np.ones((eff_batch,), dtype=np.uint8)
    aw1_np = np.ones((eff_batch,), dtype=np.uint8)
    dt0_np = np.ones((eff_batch,), dtype=np.uint8)
    dt1_np = np.ones((eff_batch,), dtype=np.uint8)
    mids_np = np.empty((eff_batch,), dtype=np.int64)

    at0 = np.zeros((eff_batch,), dtype=np.int64)
    a10 = np.zeros((eff_batch,), dtype=np.int64)
    a20 = np.zeros((eff_batch,), dtype=np.int64)
    at1 = np.zeros((eff_batch,), dtype=np.int64)
    a11 = np.zeros((eff_batch,), dtype=np.int64)
    a21 = np.zeros((eff_batch,), dtype=np.int64)

    tel = MatchTelemetry(eff_batch)
    max_steps = (max_ticks // max(frame_skip, 1)) + 16
    remaining = n_games

    while remaining > 0:
        take = min(eff_batch, remaining)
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
        finished = np.zeros(eff_batch, dtype=bool)
        if take < eff_batch:
            finished[take:] = True
        tel.reset_batch()

        for _ in range(max_steps):
            o0_f32 = _bf16_u16_to_f32(obs0_np)
            o1_f32 = _bf16_u16_to_f32(obs1_np)
            for i in range(eff_batch):
                if finished[i]:
                    at0[i] = at1[i] = ACT_WAIT1
                    a10[i] = a20[i] = a11[i] = a21[i] = 0
                    continue
                a, x1, x2 = ctrl.act_single(o0_f32[i], tm0_np[i], pm0_np[i], cand0_np[i])
                at0[i], a10[i], a20[i] = a, x1, x2
                tel.record_step(i, o0_f32[i], a, x1)

                b, y1, y2 = ctrl.act_single(o1_f32[i], tm1_np[i], pm1_np[i], cand1_np[i])
                at1[i], a11[i], a21[i] = b, y1, y2

            env.step_v5_into_bf16(
                at0, a10, a20,
                at1, a11, a21,
                obs0_np, tm0_np, pm0_np,
                rew_np, done_np, rnd_np, win_np, aw0_np, dt0_np,
                obs_p1=obs1_np,
                type_mask_p1=tm1_np,
                ptr_mask_p1=pm1_np,
                awake_p1=aw1_np,
                dt_p1=dt1_np,
                place_mode="oracle_ptr",
                cand_bits_p0=cand0_np,
                cand_bits_p1=cand1_np,
                map_ids=mids_np,
            )
            done_mask = done_np > 0.5
            if done_mask.any():
                just_done = done_mask & (~finished)
                for i in np.flatnonzero(just_done):
                    finished[i] = True
                    tel.record_done(i, int(win_np[i]), int(rnd_np[i]), o0_f32[i])
            if finished.all():
                break
        remaining -= take

    return tel.summarize()


def format_report_md(report: Dict[str, Any]) -> str:
    lines = [
        "# Experiment #1 — Upgraded-Farm Defensive DFA Feasibility Report",
        "",
        f"- **Timestamp (UTC):** `{report['timestamp_utc']}`",
        f"- **sim_hash:** `{report['sim_hash']}`",
        f"- **Map:** `{report['map_path']}` (100% map-agnostic via `compute_placement_oracle`, `grid_step=8.0, top_k=64, min_dist_px=24.0`)",
        f"- **Frame skip:** `{report['frame_skip']}` (3.33 Hz) | **Max ticks:** `{report['max_ticks']}` | **Neural sim2real:** `True`",
        f"- **Elapsed:** `{report['elapsed_s']:.1f}s`",
        "",
        "## 1. Matchup Scoreboard",
        "",
        "| Opponent | N | DFA WR% [95% Wilson CI] | W-D-L | P0 / P1 WR% | Avg R (Med / Max) | R18+% | R25+% | R30+% | R35+% |",
        "| :--- | ---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: |",
    ]
    for name, r in report["matches"].items():
        seat = f"{r['p0_wr_pct']:.1f}% / {r['p1_wr_pct']:.1f}%" if "p0_wr_pct" in r else "P0"
        lines.append(
            f"| `{name}` | {r['completed']} | **{r['wr_pct']:.1f}%** [{r['ci_lo_pct']:.1f}%, {r['ci_hi_pct']:.1f}%] | "
            f"{r['wins']}-{r['draws']}-{r['losses']} | {seat} | "
            f"{r['avg_round']:.1f} ({r['median_round']:.0f} / {r['max_round']}) | "
            f"{r['r18_pct']:.1f}% | {r['r25_pct']:.1f}% | {r['r30_pct']:.1f}% | {r['r35_pct']:.1f}% |"
        )

    lines += [
        "",
        "## 2. Economy, Upgraded Farming & Ability Telemetry",
        "",
        "| Opponent | UpgFarmP1 | Max 2-0+ | Max 3-0+ | Max 4-0+ | Max 4-2 BRF | GZ Acts | SMFC Acts | TowerBoost | Spikes |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, r in report["matches"].items():
        lines.append(
            f"| `{name}` | {r['upg_farm_p1']:.2f} | {r['max_plantation']:.2f} | {r['max_republic']:.2f} | "
            f"{r['max_brf']:.2f} | {r['max_42_brf']:.2f} | {r['gz_acts']:.2f} | {r['smfc_acts']:.2f} | "
            f"{r['tb_uses']:.2f} | {r['spikes_uses']:.2f} |"
        )

    lines += [
        "",
        "## 3. Net Worth Comparison (Cash + 0.80×Board) at R12 / R15 / R18 / R22",
        "",
        "| Opponent | R12 (DFA vs Opp, Δ) | R15 (DFA vs Opp, Δ) | R18 (DFA vs Opp, Δ) | R22 (DFA vs Opp, Δ) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for name, r in report["matches"].items():
        cols = []
        for mr in ("R12", "R15", "R18", "R22"):
            nw = r["net_worth"][mr]
            if nw["n"] > 0:
                cols.append(f"${nw['dfa_nw_mean']:,.0f} vs ${nw['opp_nw_mean']:,.0f} ({nw['diff_mean']:+,.0f}, n={nw['n']})")
            else:
                cols.append("—")
        lines.append(f"| `{name}` | " + " | ".join(cols) + " |")

    lines += [
        "",
        "## 4. Loss Forensics (Every DFA Ref Loss)",
        "",
    ]
    for name, r in report["matches"].items():
        lf = r["loss_forensics"]
        lines.append(f"### `{name}` ({lf['n_losses']} losses)")
        if lf["n_losses"] == 0:
            lines.append("- Zero losses!")
            lines.append("")
            continue
        lines.append(f"- **Death round histogram:** `{lf['death_round_hist']}`")
        lines.append(f"- **Sent max layer at death:** `{lf['sent_max_layer_hist']}` (Camo: `{lf['sent_camo_pct']}%`, Regrow: `{lf['sent_regrow_pct']}%`)")
        lines.append(f"- **AI max layer at death:** `{lf['ai_max_layer_hist']}`")
        lines.append(f"- **Mean Cash / Net Worth at death:** `${lf['mean_cash_at_death']:,.0f}` / `${lf['mean_nw_at_death']:,.0f}`")
        lines.append("")
    return "\n".join(lines) + "\n"


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Experiment #1: Upgraded-Farm Defensive DFA Feasibility")
    p.add_argument("--games", type=int, default=200, help="Games per matchup (mirror-balanced for neural)")
    p.add_argument("--mirror-games", type=int, default=100, help="Games for Self-Mirror endurance test")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--frame-skip", type=int, default=6)
    p.add_argument("--max-ticks", type=int, default=20000)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--map-path", default="data/maps/offside.toml")
    p.add_argument("--out-dir", default="logs/exp1_dfa_feasibility")
    p.add_argument("--report-name", default="dfa_feasibility_pass4")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    sim_hash_val = str(btdb_env.sim_hash(args.data_dir, [args.map_path]))

    t0 = time.perf_counter()
    matches: Dict[str, Any] = {}

    neural_opps = [
        ("v4_macro_v1", "checkpoints_macro_v1/v4_macro_v1/spatial_latest.pt"),
        ("exploiter_vs_macro_v1", "checkpoints_macro_v1/exploiter_vs_macro_v1/spatial_latest.pt"),
        ("v4_champ_v3", "checkpoints_gate4/v4_champ_v3/spatial_latest.pt"),
    ]
    for idx, (label, ckpt_path) in enumerate(neural_opps):
        ts = time.perf_counter()
        res = eval_dfa_vs_v4_neural(
            ckpt_path, args.data_dir, args.map_path,
            args.games, args.batch_size, args.frame_skip, args.max_ticks,
            device, amp_dtype, sim_hash_val, seed=args.seed + idx * 101,
        )
        matches[label] = res
        print(
            f"[Exp1] DFA Ref vs {label:22s}: WR={res['wr_pct']:5.1f}% [{res['ci_lo_pct']:4.1f}%, {res['ci_hi_pct']:4.1f}%] "
            f"(P0={res['p0_wr_pct']:.1f}%, P1={res['p1_wr_pct']:.1f}%) | AvgR={res['avg_round']:.1f} R18+={res['r18_pct']:.0f}% "
            f"R25+={res['r25_pct']:.0f}% | 2-0={res['max_plantation']:.1f} 3-0={res['max_republic']:.1f} 4-2={res['max_42_brf']:.1f} "
            f"GZ={res['gz_acts']:.1f} SMFC={res['smfc_acts']:.1f} ({time.perf_counter()-ts:.1f}s)",
            flush=True,
        )

    ts = time.perf_counter()
    res_gm = eval_dfa_vs_grandmaster(
        args.data_dir, args.map_path,
        args.games, args.batch_size, args.frame_skip, args.max_ticks,
        seed=args.seed + 400,
    )
    matches["Grandmaster"] = res_gm
    print(
        f"[Exp1] DFA Ref vs {'Grandmaster':22s}: WR={res_gm['wr_pct']:5.1f}% [{res_gm['ci_lo_pct']:4.1f}%, {res_gm['ci_hi_pct']:4.1f}%] "
        f"| AvgR={res_gm['avg_round']:.1f} R25+={res_gm['r25_pct']:.0f}% R30+={res_gm['r30_pct']:.0f}% "
        f"| 2-0={res_gm['max_plantation']:.1f} 3-0={res_gm['max_republic']:.1f} 4-2={res_gm['max_42_brf']:.1f} "
        f"GZ={res_gm['gz_acts']:.1f} SMFC={res_gm['smfc_acts']:.1f} ({time.perf_counter()-ts:.1f}s)",
        flush=True,
    )

    ts = time.perf_counter()
    res_mir = eval_dfa_self_mirror(
        args.data_dir, args.map_path,
        args.mirror_games, args.batch_size, args.frame_skip, args.max_ticks,
        seed=args.seed + 500,
    )
    matches["Self-Mirror"] = res_mir
    print(
        f"[Exp1] DFA Ref vs {'Self-Mirror':22s}: AvgR={res_mir['avg_round']:.1f} (Med={res_mir['median_round']:.0f}, Max={res_mir['max_round']}) "
        f"R25+={res_mir['r25_pct']:.0f}% R30+={res_mir['r30_pct']:.0f}% R35+={res_mir['r35_pct']:.0f}% "
        f"| 2-0={res_mir['max_plantation']:.1f} 3-0={res_mir['max_republic']:.1f} 4-2={res_mir['max_42_brf']:.1f} "
        f"GZ={res_mir['gz_acts']:.1f} SMFC={res_mir['smfc_acts']:.1f} ({time.perf_counter()-ts:.1f}s)",
        flush=True,
    )

    elapsed = time.perf_counter() - t0
    report = {
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sim_hash": sim_hash_val,
        "map_path": args.map_path,
        "frame_skip": int(args.frame_skip),
        "max_ticks": int(args.max_ticks),
        "elapsed_s": round(elapsed, 2),
        "matches": matches,
    }
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    md = format_report_md(report)
    (out_dir / f"{args.report_name}.md").write_text(md, encoding="utf-8")
    (out_dir / f"{args.report_name}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n" + md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
