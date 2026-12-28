"""
Offside-Farm Stage-3.0A DfaReferenceBot (mode=26) Verification (`db7976d`) — Strictly CPU-only.

Verifies 5 focused checks (40g each = 200 total games, mode=26 DfaReferenceBot,
seat=P0 RL vs seat=P1 Rust Bot, data/maps/offside.toml):
  Check 1:  farm_s1_macro/ckpt_u1200.pt vs DfaRef (40g, Offside) — R19-R20 AI leaks / ODS / TB
  Check 2:  farm_s2_combat/ckpt_u1000.pt vs DfaRef (40g, Offside) — R19-R20 AI leaks / ODS / TB
  Check 3:  exp_farm2_cross/latest.pt vs DfaRef (40g, Offside) — R14-R16 2nd-wave SMFC resell + ODS + Trips
  Check 4a: v3_s1_u300 vs DfaRef (40g, Offside, paired seed 228614) — H6 / anti-TB-bait regression
  Check 4b: track1_u500 vs DfaRef (40g, Offside, paired seed 228614) — R9-R10 SpacedWhites regression
  Global:   Confirm 0 sub-BRF (tier1 < 4) Path-2 BananaFarm upgrades across all 200 games!

Strict CPU-only guards:
  - Enforces CUDA_VISIBLE_DEVICES="-1" before importing torch and asserts not torch.cuda.is_available()
  - Caps RAYON/OMP/MKL/torch threads to 2
  - Never reports raw SPS.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["RAYON_NUM_THREADS"] = "2"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import argparse
import collections
import datetime as _dt
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

torch.set_num_threads(2)
try:
    torch.set_num_interop_threads(1)
except Exception:
    pass

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import btdb_env
from rl.cand_map_summary import build_cand_map_summary
from rl.train_v5 import (
    SPATIAL_WORDS,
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
    make_strategy_z_tensor,
)
from scripts.forensics_matchup import (
    ExactDeathReplayer,
    _diff_bot_actions_between_snaps,
    _load_ckpt_with_meta,
    extract_defense_state,
    extract_killing_exit_threat,
    parse_map_path_lengths,
    parse_snapshot_json,
    wilson_ci,
)


def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _extract_board_counts(p: Dict[str, Any]) -> Dict[str, Any]:
    f00 = f10 = f20p = f30p = f40p = f42 = f_tot = 0
    sub_brf_p2_farms: List[Tuple[int, int, int]] = []
    brf_p2_farms = 0
    jugg = jugg42 = trip = trip23 = smfc = 0
    ods = ods13 = gz = gz_ready = 0
    smfc_map: Dict[int, float] = {}
    for t in p.get("towers", []):
        tid = int(t.get("id", 0))
        kind = str(t.get("kind", ""))
        p1 = int(t.get("path1", 0))
        p2 = int(t.get("path2", 0))
        if kind == "BananaFarm":
            f_tot += 1
            if p1 < 4 and p2 > 0:
                sub_brf_p2_farms.append((tid, p1, p2))
            if p1 >= 4 and p2 > 0:
                brf_p2_farms += 1
            if p1 == 0 and p2 == 0:
                f00 += 1
            elif p1 == 1:
                f10 += 1
            if p1 >= 2:
                f20p += 1
            if p1 >= 3:
                f30p += 1
            if p1 >= 4:
                f40p += 1
                if p2 >= 2:
                    f42 += 1
        elif kind == "DartMonkey":
            if p1 >= 4:
                jugg += 1
                if p2 >= 2:
                    jugg42 += 1
            if p2 == 3:
                trip += 1
                if p1 >= 2:
                    trip23 += 1
            elif p2 >= 4:
                smfc += 1
                smfc_map[tid] = float(t.get("ability_cooldown", 0.0))
        elif kind == "MonkeyAce":
            if p2 == 3:
                ods += 1
                if p1 >= 1:
                    ods13 += 1
            elif p2 >= 4:
                gz += 1
                if float(t.get("ability_cooldown", 1.0)) <= 0.0:
                    gz_ready += 1
    tower_sig = tuple(
        sorted(
            (int(t.get("id", 0)), str(t.get("kind", "")), int(t.get("path1", 0)), int(t.get("path2", 0)))
            for t in p.get("towers", [])
        )
    )
    return {
        "f_tot": f_tot,
        "f00": f00,
        "f10": f10,
        "f20p": f20p,
        "f30p": f30p,
        "f40p": f40p,
        "f42": f42,
        "sub_brf_p2_farms": sub_brf_p2_farms,
        "brf_p2_farms": brf_p2_farms,
        "jugg": jugg,
        "jugg42": jugg42,
        "trip": trip,
        "trip23": trip23,
        "smfc": smfc,
        "smfc_map": smfc_map,
        "ods": ods,
        "ods13": ods13,
        "gz": gz,
        "gz_ready": gz_ready,
        "cash": float(p.get("cash", 0.0)),
        "eco": float(p.get("eco", 0.0)),
        "lives": float(p.get("lives", 150.0)),
        "bb_left": int(p.get("bloon_boosts_left", 0)),
        "tb_left": int(p.get("tower_boosts_left", 0)),
        "spikes_left": int(p.get("spikes_left", 0)),
        "tower_sig": tower_sig,
    }


class GameTelemetryTracker:
    """Lossless per-game telemetry tracker for Stage-3.0A DfaReferenceBot (mode=26)."""

    def __init__(self, record_trace: bool = False) -> None:
        self.record_trace = bool(record_trace)

        # P0 (RL) metrics
        self.p0_peak_f20 = 0
        self.p0_peak_f30 = 0
        self.p0_peak_f40 = 0
        self.p0_peak_f42 = 0
        self.p0_peak_smfc = 0
        self.p0_peak_trip = 0
        self.p0_max_eco = 0.0

        # P1 (Rust Bot) full-game metrics
        self.peak_f20 = 0
        self.peak_f30 = 0
        self.peak_f40 = 0
        self.peak_f42 = 0
        self.peak_jugg = 0
        self.peak_trip = 0
        self.peak_trip_r8_10 = 0
        self.peak_trip_r11_15 = 0
        self.peak_trip_r14_17 = 0
        self.peak_smfc = 0
        self.ever_ods = False
        self.ever_ods13 = False
        self.r11_15_ods_built = False
        self.r14_17_ods_built = False
        self.r14_17_ods13_built = False
        self.r14_17_ods13_after_smfc = False
        self.r18p_ods_present = False
        self.r18p_ods13_present = False
        self.ever_gz = False
        self.ever_smfc = False
        self.min_eco = 1e9
        self.end_eco = 0.0
        self.hit_zero_eco = False
        self.eco_suicide_no_farm = False

        # Sub-BRF Path-2 BananaFarm invariant check (MUST BE ZERO!)
        self.sub_brf_p2_violations: List[Dict[str, Any]] = []
        self._seen_sub_brf_keys: set[Tuple[int, int, int]] = set()
        self.saw_valid_brf_p2 = False

        # R13-R17 SMFC resell-refresh & 2nd-wave defense forensics
        self.smfc_ids_seen_r13_17: set[int] = set()
        self.smfc_activations_r13_17 = 0
        self.smfc_activations_r14_17 = 0
        self.atomic_smfc_resell_r14_17 = 0
        self.cd_smfc_sold_r14_17 = 0
        self.smfc_resell_r18_20 = 0
        self.tb_used_r18_20 = 0

        # R8-R10 telemetry
        self.bot_tb_left_at_r8_0: Optional[int] = None
        self.bot_tb_left_at_r11_0: Optional[int] = None
        self.bot_tb_used_r8_10 = 0
        self.bot_min_lives_r8_10 = 150.0

        # H6 R11-R14 telemetry
        self.bot_tb_left_at_r13_0: Optional[int] = None
        self.bot_r13_0_f_tot: Optional[int] = None
        self.bot_r13_0_f20p: Optional[int] = None
        self.bot_r13_0_trips: Optional[int] = None
        self.bot_r13_0_ods: Optional[int] = None
        self.bot_r14_start_farms: Optional[int] = None
        self.bot_r14_start_f20p: Optional[int] = None
        self.bot_r14_end_farms: Optional[int] = None
        self.bot_r14_end_f20p: Optional[int] = None
        self.bot_r14_min_farms = 99
        self.bot_r15_start_farms: Optional[int] = None
        self.bot_r15_start_f20p: Optional[int] = None

        # Round progression flags
        self.reached_r11 = False
        self.reached_r13 = False
        self.reached_r14 = False
        self.reached_r15 = False
        self.reached_r16 = False
        self.reached_r17 = False
        self.reached_r18 = False
        self.reached_r20 = False
        self.reached_r22 = False
        self.reached_r25 = False
        self.reached_r26 = False

        # R16-R25 & R20+ metrics
        self.r16_25_peak_f20 = 0
        self.r20_peak_f20 = 0
        self.r20_peak_f30 = 0
        self.r20_peak_f40 = 0
        self.r20_peak_f42 = 0
        self.r20_min_eco = 1e9
        self.r20_end_eco = 0.0
        self.r25_start_farms: Optional[int] = None
        self.r25_min_farms = 99
        self.r26_start_farms: Optional[int] = None
        self.r26_ever_gz = False
        self.r26_max_cash = 0.0

        self._r26_idle_cur = 0.0
        self.r26_max_freeze_s = 0.0

        # Lossless send counts
        self.send_counts: Dict[str, int] = collections.Counter()
        self._seen_hist_keys: set[Tuple[int, int]] = set()
        self.hist_moab_total = 0
        self.hist_bfb_total = 0
        self.hist_zomg_reg_total = 0
        self.hist_fc_zomg_total = 0
        self.first_brf_round: Optional[int] = None
        self.first_brf_time_s: Optional[float] = None
        self.first_zomg_round: Optional[int] = None
        self.first_bfb_round: Optional[int] = None

        self._prev_st: Optional[Dict[str, Any]] = None
        self._prev_bot: Optional[Dict[str, Any]] = None
        self._prev_time_s: Optional[float] = None

        self.trace_rounds: Dict[int, Dict[str, Any]] = {}
        self.trace_events: List[str] = []

    def update(self, st: Dict[str, Any]) -> None:
        rnd = int(st.get("round", 1))
        t_s = float(st.get("time_s", 0.0))
        dt_s = max(0.0, t_s - self._prev_time_s) if self._prev_time_s is not None else 0.0

        p0 = st["players"][0]
        p1 = st["players"][1]

        b0 = _extract_board_counts(p0)
        if b0["f20p"] > self.p0_peak_f20:
            self.p0_peak_f20 = b0["f20p"]
        if b0["f30p"] > self.p0_peak_f30:
            self.p0_peak_f30 = b0["f30p"]
        if b0["f40p"] > self.p0_peak_f40:
            self.p0_peak_f40 = b0["f40p"]
        if b0["f42"] > self.p0_peak_f42:
            self.p0_peak_f42 = b0["f42"]
        if b0["smfc"] > self.p0_peak_smfc:
            self.p0_peak_smfc = b0["smfc"]
        if b0["trip"] > self.p0_peak_trip:
            self.p0_peak_trip = b0["trip"]
        if b0["eco"] > self.p0_max_eco:
            self.p0_max_eco = b0["eco"]

        b1 = _extract_board_counts(p1)

        # Invariant check: 0 sub-BRF (tier1 < 4) Path-2 BananaFarm upgrades on DfaRef (P1)
        if b1["sub_brf_p2_farms"]:
            for tid, fp1, fp2 in b1["sub_brf_p2_farms"]:
                vkey = (tid, fp1, fp2)
                if vkey not in self._seen_sub_brf_keys:
                    self._seen_sub_brf_keys.add(vkey)
                    self.sub_brf_p2_violations.append(
                        {"round": rnd, "time_s": round(t_s, 2), "tower_id": tid, "path1": fp1, "path2": fp2}
                    )
        if b1["brf_p2_farms"] > 0:
            self.saw_valid_brf_p2 = True

        # Lossless blimp send tracking via p0.sent_groups_history
        for ts_g, cost_g in p0.get("sent_groups_history", []):
            c_int = int(round(float(cost_g)))
            key_g = (int(round(float(ts_g) * 1000.0)), c_int)
            if key_g in self._seen_hist_keys:
                continue
            self._seen_hist_keys.add(key_g)
            if c_int == 1500:
                self.hist_moab_total += 1
            elif c_int == 2500:
                self.hist_bfb_total += 1
                if self.first_bfb_round is None:
                    self.first_bfb_round = rnd
                if b1["eco"] < 150.0 and b1["f40p"] == 0 and b1["f30p"] == 0:
                    self.eco_suicide_no_farm = True
                if self.record_trace:
                    self.trace_events.append(
                        f"R{rnd} t={t_s:.1f}s: SENT BFB ($2500, cash=${b1['cash']:.0f} f40={b1['f40p']} f30={b1['f30p']} eco={b1['eco']:.0f})"
                    )
            elif c_int == 9000:
                self.hist_zomg_reg_total += 1
                if self.first_zomg_round is None:
                    self.first_zomg_round = rnd
                if self.record_trace:
                    self.trace_events.append(
                        f"R{rnd} t={t_s:.1f}s: SENT Zomg ($9000, cash=${b1['cash']:.0f} f40={b1['f40p']} f30={b1['f30p']} eco={b1['eco']:.0f})"
                    )
            elif c_int == 10000:
                self.hist_fc_zomg_total += 1
                if self.first_zomg_round is None:
                    self.first_zomg_round = rnd

        if b1["f20p"] > self.peak_f20:
            self.peak_f20 = b1["f20p"]
        if b1["f30p"] > self.peak_f30:
            self.peak_f30 = b1["f30p"]
        if b1["f40p"] > self.peak_f40:
            self.peak_f40 = b1["f40p"]
            if self.first_brf_round is None and b1["f40p"] >= 1:
                self.first_brf_round = rnd
                self.first_brf_time_s = round(t_s, 2)
                if self.record_trace:
                    self.trace_events.append(
                        f"R{rnd} t={t_s:.1f}s: BRF#{b1['f40p']} built (4-2={b1['f42']}, cash=${b1['cash']:.0f})"
                    )
        if b1["f42"] > self.peak_f42:
            self.peak_f42 = b1["f42"]
        if b1["jugg"] > self.peak_jugg:
            self.peak_jugg = b1["jugg"]
        if b1["trip"] > self.peak_trip:
            self.peak_trip = b1["trip"]
        if 8 <= rnd <= 10:
            if b1["trip"] > self.peak_trip_r8_10:
                self.peak_trip_r8_10 = b1["trip"]
            if b1["lives"] < self.bot_min_lives_r8_10:
                self.bot_min_lives_r8_10 = b1["lives"]
        if 11 <= rnd <= 15 and b1["trip"] > self.peak_trip_r11_15:
            self.peak_trip_r11_15 = b1["trip"]
        if 14 <= rnd <= 17 and b1["trip"] > self.peak_trip_r14_17:
            self.peak_trip_r14_17 = b1["trip"]
        if b1["smfc"] > self.peak_smfc:
            self.peak_smfc = b1["smfc"]
        if b1["smfc"] >= 1:
            self.ever_smfc = True
            if 13 <= rnd <= 17:
                for tid in b1["smfc_map"]:
                    self.smfc_ids_seen_r13_17.add(tid)
        if b1["ods"] >= 1 or b1["gz"] >= 1:
            self.ever_ods = True
            if 11 <= rnd <= 15:
                self.r11_15_ods_built = True
            if 14 <= rnd <= 17:
                self.r14_17_ods_built = True
            if rnd >= 18:
                self.r18p_ods_present = True
        if b1["ods13"] >= 1 or b1["gz"] >= 1:
            self.ever_ods13 = True
            if 14 <= rnd <= 17:
                self.r14_17_ods13_built = True
                if self.ever_smfc:
                    self.r14_17_ods13_after_smfc = True
            if rnd >= 18:
                self.r18p_ods13_present = True
        if b1["gz"] >= 1:
            self.ever_gz = True
        if b1["eco"] < self.min_eco:
            self.min_eco = b1["eco"]
        self.end_eco = b1["eco"]
        if b1["eco"] <= 0.1:
            self.hit_zero_eco = True

        # Round checkpoints
        if rnd >= 8 and self.bot_tb_left_at_r8_0 is None:
            self.bot_tb_left_at_r8_0 = b1["tb_left"]
        if rnd >= 11:
            self.reached_r11 = True
            if self.bot_tb_left_at_r11_0 is None:
                self.bot_tb_left_at_r11_0 = b1["tb_left"]
        if rnd >= 13:
            self.reached_r13 = True
            if self.bot_tb_left_at_r13_0 is None:
                self.bot_tb_left_at_r13_0 = b1["tb_left"]
                self.bot_r13_0_f_tot = b1["f_tot"]
                self.bot_r13_0_f20p = b1["f20p"]
                self.bot_r13_0_trips = b1["trip"]
                self.bot_r13_0_ods = b1["ods"]
        if rnd >= 14:
            self.reached_r14 = True
            if self.bot_r14_start_farms is None:
                self.bot_r14_start_farms = b1["f_tot"]
                self.bot_r14_start_f20p = b1["f20p"]
            if rnd == 14:
                self.bot_r14_end_farms = b1["f_tot"]
                self.bot_r14_end_f20p = b1["f20p"]
                if b1["f_tot"] < self.bot_r14_min_farms:
                    self.bot_r14_min_farms = b1["f_tot"]
        if rnd >= 15:
            self.reached_r15 = True
            if self.bot_r15_start_farms is None:
                self.bot_r15_start_farms = b1["f_tot"]
                self.bot_r15_start_f20p = b1["f20p"]
        if rnd >= 16:
            self.reached_r16 = True
        if rnd >= 17:
            self.reached_r17 = True
        if 16 <= rnd <= 25 and b1["f20p"] > self.r16_25_peak_f20:
            self.r16_25_peak_f20 = b1["f20p"]
        if rnd >= 18:
            self.reached_r18 = True
        if rnd >= 20:
            self.reached_r20 = True
            if b1["f20p"] > self.r20_peak_f20:
                self.r20_peak_f20 = b1["f20p"]
            if b1["f30p"] > self.r20_peak_f30:
                self.r20_peak_f30 = b1["f30p"]
            if b1["f40p"] > self.r20_peak_f40:
                self.r20_peak_f40 = b1["f40p"]
            if b1["f42"] > self.r20_peak_f42:
                self.r20_peak_f42 = b1["f42"]
            if b1["eco"] < self.r20_min_eco:
                self.r20_min_eco = b1["eco"]
            self.r20_end_eco = b1["eco"]
        if rnd >= 22:
            self.reached_r22 = True
        if rnd >= 25:
            self.reached_r25 = True
            if self.r25_start_farms is None:
                self.r25_start_farms = b1["f_tot"]
            if rnd == 25 and b1["f_tot"] < self.r25_min_farms:
                self.r25_min_farms = b1["f_tot"]
        if rnd >= 26:
            self.reached_r26 = True
            if self.r26_start_farms is None:
                self.r26_start_farms = b1["f_tot"]
            if b1["gz"] >= 1:
                self.r26_ever_gz = True
            if b1["cash"] > self.r26_max_cash:
                self.r26_max_cash = b1["cash"]

        # Diff against previous snapshot
        bot_acted = False
        if self._prev_st is not None and self._prev_bot is not None:
            if b1["tb_left"] < self._prev_bot["tb_left"]:
                delta_tb = self._prev_bot["tb_left"] - b1["tb_left"]
                if 8 <= rnd <= 10:
                    self.bot_tb_used_r8_10 += delta_tb
                elif 18 <= rnd <= 20:
                    self.tb_used_r18_20 += delta_tb
                if self.record_trace and rnd >= 8:
                    self.trace_events.append(
                        f"R{rnd} t={t_s:.1f}s: BOT TOWER BOOST (tb {self._prev_bot['tb_left']}->{b1['tb_left']}, lives={b1['lives']:.0f}, trips={b1['trip']}, ods={b1['ods']})"
                    )

            # Track SMFC activations and cooldown resell-refresh
            prev_smfc = self._prev_bot["smfc_map"]
            cur_smfc = b1["smfc_map"]
            sold_cd_ids = [tid for tid, cd in prev_smfc.items() if cd > 0.5 and tid not in cur_smfc]
            new_smfc_ids = [tid for tid in cur_smfc if tid not in prev_smfc]
            # Detect SMFC ability activations (either existing ID cd jumps up, or brand new ID already on cd > 10s)
            act_smfc_step = 0
            for tid, cd in cur_smfc.items():
                if tid in prev_smfc:
                    if cd > prev_smfc[tid] + 5.0:
                        act_smfc_step += 1
                else:
                    if cd > 5.0:
                        act_smfc_step += 1
            if 13 <= rnd <= 17:
                self.smfc_activations_r13_17 += act_smfc_step
            if 14 <= rnd <= 17:
                self.smfc_activations_r14_17 += act_smfc_step
                if sold_cd_ids:
                    self.cd_smfc_sold_r14_17 += len(sold_cd_ids)
                    if new_smfc_ids:
                        self.atomic_smfc_resell_r14_17 += 1
                        if self.record_trace:
                            self.trace_events.append(
                                f"R{rnd} t={t_s:.1f}s: ATOMIC COOLDOWN SMFC RESELL-REFRESH (sold={sold_cd_ids} -> new={new_smfc_ids}, act={act_smfc_step}, trips={b1['trip']}, cash=${b1['cash']:.0f})"
                            )
                    elif self.record_trace:
                        self.trace_events.append(
                            f"R{rnd} t={t_s:.1f}s: CD SMFC SOLD BACK (sold={sold_cd_ids}, trips={b1['trip']}, ods13={b1['ods13']}, f={b1['f_tot']}, cash=${b1['cash']:.0f})"
                        )
            elif 18 <= rnd <= 20 and sold_cd_ids and new_smfc_ids:
                self.smfc_resell_r18_20 += 1
                if self.record_trace:
                    self.trace_events.append(
                        f"R{rnd} t={t_s:.1f}s: R18-20 SMFC RESELL-REFRESH (sold={sold_cd_ids} -> new={new_smfc_ids}, act={act_smfc_step}, lives={b1['lives']:.0f})"
                    )

            if self.record_trace and rnd >= 11 and b1["ods13"] > self._prev_bot["ods13"]:
                self.trace_events.append(
                    f"R{rnd} t={t_s:.1f}s: BUILT 1-3 ODS (ods13={b1['ods13']}, trips={b1['trip']}, f={b1['f_tot']}, cash=${b1['cash']:.0f})"
                )

            acts = _diff_bot_actions_between_snaps(self._prev_st, st, player_idx=1)
            if acts or b1["tower_sig"] != self._prev_bot["tower_sig"]:
                bot_acted = True
            prev_cd_sum = sum(
                float(t.get("ability_cooldown", 0.0)) for t in self._prev_st["players"][1].get("towers", [])
            )
            cur_cd_sum = sum(float(t.get("ability_cooldown", 0.0)) for t in p1.get("towers", []))
            if cur_cd_sum > prev_cd_sum + 5.0:
                bot_acted = True

            for a in acts:
                if a.startswith("Send"):
                    sname = a[4:]
                    self.send_counts[sname] += 1
                    if sname in ("Zomg", "FastCooldownZomg") and self.first_zomg_round is None:
                        self.first_zomg_round = rnd
                    if sname in ("Bfb", "FastCooldownBfb") and self.first_bfb_round is None:
                        self.first_bfb_round = rnd
                    if sname == "FastCooldownBfb":
                        if b1["eco"] < 150.0 and b1["f40p"] == 0 and b1["f30p"] == 0:
                            self.eco_suicide_no_farm = True
                elif a == "Sell":
                    if self.record_trace and rnd >= 13 and b1["f_tot"] < self._prev_bot["f_tot"]:
                        self.trace_events.append(
                            f"R{rnd} t={t_s:.1f}s: Farm sold ({self._prev_bot['f_tot']}->{b1['f_tot']}, f30={b1['f30p']}, f40={b1['f40p']}, ods={b1['ods']}, gz={b1['gz']}, cash=${b1['cash']:.0f})"
                        )

            if rnd >= 26:
                if b1["cash"] >= 4000.0 and not bot_acted:
                    self._r26_idle_cur += dt_s
                    if self._r26_idle_cur > self.r26_max_freeze_s:
                        self.r26_max_freeze_s = self._r26_idle_cur
                else:
                    self._r26_idle_cur = 0.0

        if self.record_trace and rnd >= 8 and rnd not in self.trace_rounds:
            self.trace_rounds[rnd] = {
                "t_s": round(t_s, 1),
                "bot_cash": round(b1["cash"], 0),
                "bot_eco": round(b1["eco"], 0),
                "bot_lives": round(b1["lives"], 0),
                "bot_tb": b1["tb_left"],
                "bot_f_tot": b1["f_tot"],
                "bot_f20": b1["f20p"],
                "bot_f30": b1["f30p"],
                "bot_f40": b1["f40p"],
                "bot_f42": b1["f42"],
                "bot_jugg": b1["jugg"],
                "bot_trip": b1["trip"],
                "bot_smfc": b1["smfc"],
                "bot_ods": b1["ods"],
                "bot_ods13": b1["ods13"],
                "bot_gz": b1["gz"],
                "p0_eco": round(b0["eco"], 0),
                "p0_smfc": b0["smfc"],
                "p0_f20": b0["f20p"],
            }

        self._prev_st = st
        self._prev_bot = b1
        self._prev_time_s = t_s

    def finalize(self, pre_death_st: Dict[str, Any], winner_p0_code: int, term_round: int) -> Dict[str, Any]:
        self.update(pre_death_st)
        p1_end = _extract_board_counts(pre_death_st["players"][1])

        q_moab = q_bfb = q_zomg_reg = q_fc_zomg = 0
        for grp in pre_death_st["players"][0].get("incoming_sends", []):
            if bool(grp.get("started", False)):
                continue
            c_int = int(round(float(grp.get("send_cost", 0.0))))
            if c_int == 1500:
                q_moab += 1
            elif c_int == 2500:
                q_bfb += 1
                if self.first_bfb_round is None:
                    self.first_bfb_round = term_round
                if p1_end["eco"] < 150.0 and p1_end["f40p"] == 0 and p1_end["f30p"] == 0:
                    self.eco_suicide_no_farm = True
            elif c_int == 9000:
                q_zomg_reg += 1
                if self.first_zomg_round is None:
                    self.first_zomg_round = term_round
            elif c_int == 10000:
                q_fc_zomg += 1
                if self.first_zomg_round is None:
                    self.first_zomg_round = term_round

        sent_moab_reg = int(self.send_counts.get("Moab", 0))
        sent_moab_tot = max(sent_moab_reg, self.hist_moab_total + q_moab)
        sent_fc_moab = max(0, sent_moab_tot - sent_moab_reg)

        sent_bfb_reg = int(self.send_counts.get("Bfb", 0))
        sent_bfb_tot = max(sent_bfb_reg, self.hist_bfb_total + q_bfb)
        sent_fc_bfb = max(0, sent_bfb_tot - sent_bfb_reg)

        sent_zomg_reg = max(int(self.send_counts.get("Zomg", 0)), self.hist_zomg_reg_total + q_zomg_reg)
        sent_fc_zomg = self.hist_fc_zomg_total + q_fc_zomg
        sent_zomg_tot = sent_zomg_reg + sent_fc_zomg

        return {
            "p0_peak_f20": self.p0_peak_f20,
            "p0_peak_f30": self.p0_peak_f30,
            "p0_peak_f40": self.p0_peak_f40,
            "p0_peak_f42": self.p0_peak_f42,
            "p0_peak_smfc": self.p0_peak_smfc,
            "p0_peak_trip": self.p0_peak_trip,
            "p0_max_eco": round(self.p0_max_eco, 1),
            "peak_f20": self.peak_f20,
            "peak_f30": self.peak_f30,
            "peak_f40": self.peak_f40,
            "peak_f42": self.peak_f42,
            "peak_jugg": self.peak_jugg,
            "peak_trip": self.peak_trip,
            "peak_trip_r8_10": self.peak_trip_r8_10,
            "peak_trip_r11_15": self.peak_trip_r11_15,
            "peak_trip_r14_17": self.peak_trip_r14_17,
            "peak_smfc": self.peak_smfc,
            "ever_ods": self.ever_ods,
            "ever_ods13": self.ever_ods13,
            "r11_15_ods_built": self.r11_15_ods_built,
            "r14_17_ods_built": self.r14_17_ods_built,
            "r14_17_ods13_built": self.r14_17_ods13_built,
            "r14_17_ods13_after_smfc": self.r14_17_ods13_after_smfc,
            "r18p_ods_present": self.r18p_ods_present,
            "r18p_ods13_present": self.r18p_ods13_present,
            "ever_gz": self.ever_gz,
            "sub_brf_p2_violation_cnt": len(self.sub_brf_p2_violations),
            "sub_brf_p2_violations": self.sub_brf_p2_violations,
            "saw_valid_brf_p2": self.saw_valid_brf_p2,
            "smfc_unique_ids_r13_17": len(self.smfc_ids_seen_r13_17),
            "smfc_activations_r13_17": self.smfc_activations_r13_17,
            "smfc_activations_r14_17": self.smfc_activations_r14_17,
            "atomic_smfc_resell_r14_17": self.atomic_smfc_resell_r14_17,
            "cd_smfc_sold_r14_17": self.cd_smfc_sold_r14_17,
            "smfc_resell_r18_20": self.smfc_resell_r18_20,
            "tb_used_r18_20": self.tb_used_r18_20,
            "min_eco": round(self.min_eco if self.min_eco < 1e8 else 0.0, 1),
            "end_eco": round(self.end_eco, 1),
            "hit_zero_eco": self.hit_zero_eco,
            "eco_suicide_no_farm": self.eco_suicide_no_farm,
            "bot_tb_left_at_r8_0": self.bot_tb_left_at_r8_0,
            "bot_tb_left_at_r11_0": self.bot_tb_left_at_r11_0,
            "bot_tb_used_r8_10": self.bot_tb_used_r8_10,
            "bot_min_lives_r8_10": round(self.bot_min_lives_r8_10, 1),
            "bot_tb_left_at_r13_0": self.bot_tb_left_at_r13_0,
            "bot_r13_0_f_tot": self.bot_r13_0_f_tot,
            "bot_r13_0_f20p": self.bot_r13_0_f20p,
            "bot_r13_0_trips": self.bot_r13_0_trips,
            "bot_r13_0_ods": self.bot_r13_0_ods,
            "bot_r14_start_farms": self.bot_r14_start_farms,
            "bot_r14_start_f20p": self.bot_r14_start_f20p,
            "bot_r14_end_farms": self.bot_r14_end_farms,
            "bot_r14_end_f20p": self.bot_r14_end_f20p,
            "bot_r14_min_farms": None if self.bot_r14_min_farms == 99 else self.bot_r14_min_farms,
            "bot_r15_start_farms": self.bot_r15_start_farms,
            "bot_r15_start_f20p": self.bot_r15_start_f20p,
            "reached_r11": self.reached_r11 or term_round >= 11,
            "reached_r13": self.reached_r13 or term_round >= 13,
            "reached_r14": self.reached_r14 or term_round >= 14,
            "reached_r15": self.reached_r15 or term_round >= 15,
            "reached_r16": self.reached_r16 or term_round >= 16,
            "reached_r17": self.reached_r17 or term_round >= 17,
            "reached_r18": self.reached_r18 or term_round >= 18,
            "reached_r20": self.reached_r20 or term_round >= 20,
            "reached_r22": self.reached_r22 or term_round >= 22,
            "reached_r25": self.reached_r25 or term_round >= 25,
            "reached_r26": self.reached_r26 or term_round >= 26,
            "r16_25_peak_f20": self.r16_25_peak_f20,
            "r20_peak_f20": self.r20_peak_f20,
            "r20_peak_f30": self.r20_peak_f30,
            "r20_peak_f40": self.r20_peak_f40,
            "r20_peak_f42": self.r20_peak_f42,
            "r20_min_eco": round(self.r20_min_eco if self.r20_min_eco < 1e8 else self.end_eco, 1),
            "r20_end_eco": round(self.r20_end_eco if self.reached_r20 else self.end_eco, 1),
            "r25_start_farms": self.r25_start_farms,
            "r25_min_farms": None if self.r25_min_farms == 99 else self.r25_min_farms,
            "r26_start_farms": self.r26_start_farms,
            "end_farms_tot": p1_end["f_tot"],
            "end_f20p": p1_end["f20p"],
            "end_f30p": p1_end["f30p"],
            "end_f40p": p1_end["f40p"],
            "end_cash": round(p1_end["cash"], 1),
            "end_tb_left": p1_end["tb_left"],
            "end_gz": p1_end["gz"],
            "end_ods": p1_end["ods"],
            "end_ods13": p1_end["ods13"],
            "end_trips": p1_end["trip"],
            "end_smfc": p1_end["smfc"],
            "r26_ever_gz": self.r26_ever_gz,
            "r26_max_cash": round(self.r26_max_cash, 1),
            "r26_max_freeze_s": round(self.r26_max_freeze_s, 2),
            "sent_moab": sent_moab_tot,
            "sent_moab_reg": sent_moab_reg,
            "sent_fc_moab": sent_fc_moab,
            "sent_bfb": sent_bfb_tot,
            "sent_bfb_reg": sent_bfb_reg,
            "sent_fc_bfb": sent_fc_bfb,
            "sent_zomg": sent_zomg_tot,
            "sent_zomg_reg": sent_zomg_reg,
            "sent_fc_zomg": sent_fc_zomg,
            "first_brf_round": self.first_brf_round,
            "first_brf_time_s": self.first_brf_time_s,
            "first_bfb_round": self.first_bfb_round,
            "first_zomg_round": self.first_zomg_round,
            "trace_rounds": self.trace_rounds if self.record_trace else None,
            "trace_events": self.trace_events[:80] if self.record_trace else None,
        }


def replay_sleep_steps_lossless(
    replayer: ExactDeathReplayer,
    snap_before: bytes,
    p0_act: Tuple[int, int, int],
    aw0: bool,
    dt_frames: int,
    tracker: GameTelemetryTracker,
) -> None:
    replayer.macro_env.restore_env_bytes(0, snap_before)
    act0_m0 = replayer._to_wait1_action(p0_act, aw0)
    noop = (0, 0, 0)
    for m in range(max(1, int(dt_frames))):
        done_m, _r, _w = replayer._step_one(replayer.macro_env, act0_m0 if m == 0 else noop, None, is_bot_env=True)
        if done_m:
            break
        cur_st = parse_snapshot_json(bytes(replayer.macro_env.snapshot_env_bytes(0)))
        tracker.update(cur_st)


@torch.no_grad()
def eval_matchup(
    model_a: Any,
    meta_a: Dict[str, Any],
    map_slug: str,
    map_path: str,
    n_games: int,
    batch_size: int,
    seed: int,
    device: torch.device,
    sim2real_mask: torch.Tensor,
    trace_first_k: int = 12,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    data_dir = "data"
    bot_mode = 26
    bot_name = "DfaReferenceBot"
    frame_skip = 6
    max_ticks = 20000
    amp_dtype = torch.float32
    place_mode = model_a.spatial_arch
    ai_lens, sent_lens = parse_map_path_lengths(Path(map_path))

    eff_batch = max(1, min(int(batch_size), int(n_games)))
    z_cpu = (
        torch.zeros((eff_batch, int(getattr(model_a, "z_dim", 0))), device=device, dtype=amp_dtype)
        if meta_a["strategy_z"] == "zero"
        else None
    )
    if meta_a["strategy_z"] and meta_a["strategy_z"] != "zero":
        z_cpu = make_strategy_z_tensor(
            meta_a["strategy_z"], eff_batch, int(getattr(model_a, "z_dim", 0)), device, amp_dtype
        )

    env_seed = (int(seed) * 1000003 + int(bot_mode) * 97 + 1) & 0xFFFFFFFFFFFFFFFF
    env = btdb_env.VecOffsideEnv(
        data_dir, eff_batch, frame_skip, max_ticks, bot_mode, 0.0, False, [map_path], 0, True, False, env_seed
    )
    if meta_a["disable_reserve"]:
        env.set_disable_reserve(True)
    if meta_a["wait1_only"]:
        env.set_wait1_only(True)

    replayer = ExactDeathReplayer(data_dir, map_path, frame_skip, max_ticks, bot_mode, place_mode)

    bit_masks_64 = _make_bit_masks_64(device)
    bit_masks_24 = _make_bit_masks_24(device)
    bit_masks_16 = _make_bit_masks_16(device)

    if place_mode == "oracle_ptr":
        cf_np, cxy_np = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
        cand_feats_g = torch.from_numpy(cf_np).to(device, dtype=amp_dtype)
        oracle_keys = model_a.encode_oracle_static_keys(cand_feats_g)
        cand_xy_g = torch.from_numpy(cxy_np).to(device, dtype=torch.float32)
        map_summaries_g = build_cand_map_summary(cand_feats_g).to(device=device, dtype=amp_dtype)
        static_grid = None
    else:
        oracle_keys = cand_xy_g = map_summaries_g = None
        sp_tab = torch.from_numpy(env.map_spatial_table()).to(device, dtype=amp_dtype)
        static_grid = model_a.build_static_map_grid(sp_tab)

    obs_np = np.empty((eff_batch, V5_OBS_DIM), dtype=np.uint16)
    tm_np = np.empty((eff_batch, V5_NUM_TYPES), dtype=np.bool_)
    pm_np = np.empty((eff_batch, V5_NUM_PTR_TYPES), dtype=np.uint32)
    cand_np = np.empty((eff_batch, 3, 2), dtype=np.uint64) if place_mode == "oracle_ptr" else None
    cb_np = np.empty((eff_batch, 3, SPATIAL_WORDS), dtype=np.uint64) if place_mode == "resunet_micro" else None
    rew_np = np.empty((eff_batch,), dtype=np.float32)
    done_np = np.empty((eff_batch,), dtype=np.float32)
    rnd_np = np.empty((eff_batch,), dtype=np.int32)
    win_np = np.empty((eff_batch,), dtype=np.int32)
    aw_np = np.ones((eff_batch,), dtype=np.uint8)
    dt_np = np.ones((eff_batch,), dtype=np.uint8)
    mids_np = np.empty((eff_batch,), dtype=np.int64)

    max_steps = (max_ticks // frame_skip) + 16
    games: List[Dict[str, Any]] = []
    remaining = int(n_games)
    batch_idx = 0

    torch.manual_seed(int(seed) & 0x7FFFFFFF)

    while remaining > 0:
        take = min(eff_batch, remaining)
        env.reset_v5_into_bf16(
            obs_np,
            tm_np,
            pm_np,
            place_mode=place_mode,
            cand_bits_p0=cand_np,
            coarse_bits_p0=cb_np,
            map_ids=mids_np,
        )
        aw_np.fill(1)
        h = model_a.init_hidden(eff_batch, device, dtype=amp_dtype)
        finished = np.zeros(eff_batch, dtype=bool)
        if take < eff_batch:
            finished[take:] = True

        trackers = [
            GameTelemetryTracker(record_trace=(batch_idx * eff_batch + i < trace_first_k))
            for i in range(eff_batch)
        ]
        prev_snaps: List[Optional[bytes]] = [None] * eff_batch
        prev_rounds = np.ones(eff_batch, dtype=np.int32)

        for step_idx in range(max_steps):
            if finished.all():
                break

            # Inspect EVERY step losslessly (R1..end) so sub-BRF P2 farm check has 0 blind spots
            for i in range(take):
                if finished[i]:
                    continue
                snap_b = bytes(env.snapshot_env_bytes(i))
                prev_snaps[i] = snap_b
                st_cur = parse_snapshot_json(snap_b)
                prev_rounds[i] = int(st_cur.get("round", 1))
                trackers[i].update(st_cur)

            obs_priv_g = torch.from_numpy(obs_np).view(torch.bfloat16).to(device, dtype=amp_dtype)
            obs_act_g = apply_sim2real_obs_mask(obs_priv_g, sim2real_mask)
            tm_g = torch.from_numpy(tm_np).to(device)
            if meta_a["forbid_farm"]:
                tm_g[:, 4] = False
                tm_g[:, 21] = False
            if meta_a["disable_reserve"]:
                tm_g[:, 18:24] = False
            if meta_a["wait1_only"]:
                tm_g[:, 1:3] = False

            pm_g = torch.from_numpy(pm_np.view(np.int32)).to(device)
            pb_src = cand_np if place_mode == "oracle_ptr" else cb_np
            pb_g = torch.from_numpy(pb_src.view(np.int64)).to(device)
            mi_g = torch.from_numpy(mids_np).to(device)
            aw_bool = aw_np > 0
            aw_g = torch.from_numpy(aw_bool).to(device)

            out = act_v5_batch(
                model=model_a,
                env=env,
                player_idx=0,
                env_indices_np=None,
                obs_actor_gpu=obs_act_g,
                obs_priv_gpu=None,
                tmask_gpu=tm_g,
                pmask_gpu=pm_g,
                place_bits_gpu=pb_g,
                map_ids_gpu=mi_g,
                awake_mask_gpu=aw_g,
                h=h,
                hc=None,
                bit_masks_64=bit_masks_64,
                bit_masks_24=bit_masks_24,
                bit_masks_16=bit_masks_16,
                oracle_static_keys=oracle_keys,
                oracle_cand_xy=cand_xy_g,
                static_map_grid=static_grid,
                z_gpu=z_cpu,
                greedy=False,
                compute_logp=False,
                amp_dtype=amp_dtype,
                map_summaries=map_summaries_g,
            )
            h = out["h"]
            at_np = out["at_np"]
            a1_np = out["arg1_np"]
            a2_np = out["arg2_np"]

            env.step_v5_into_bf16(
                at_np,
                a1_np,
                a2_np,
                None,
                None,
                None,
                obs_np,
                tm_np,
                pm_np,
                rew_np,
                done_np,
                rnd_np,
                win_np,
                aw_np,
                dt_np,
                place_mode=place_mode,
                cand_bits_p0=cand_np,
                coarse_bits_p0=cb_np,
                map_ids=mids_np,
            )

            done_mask = done_np > 0.5
            for i in range(take):
                if finished[i]:
                    continue
                act_tup = (int(at_np[i]), int(a1_np[i]), int(a2_np[i]))
                dt_i = int(dt_np[i])
                if done_mask[i]:
                    assert prev_snaps[i] is not None
                    if dt_i > 1:
                        replay_sleep_steps_lossless(replayer, prev_snaps[i], act_tup, bool(aw_bool[i]), dt_i, trackers[i])
                    st_pre, term_tk, term_t, term_r, _ = replayer.replay_final_step(
                        prev_snaps[i], act_tup, bool(aw_bool[i]), None, False, int(win_np[i]), int(rnd_np[i])
                    )
                    w_code = int(win_np[i])
                    tel = trackers[i].finalize(st_pre, w_code, term_r)
                    p0_def = extract_defense_state(st_pre["players"][0])
                    p1_def = extract_defense_state(st_pre["players"][1])
                    p0_thr = extract_killing_exit_threat(st_pre["players"][0], ai_lens, sent_lens)["primary"]
                    p1_thr = extract_killing_exit_threat(st_pre["players"][1], ai_lens, sent_lens)["primary"]
                    games.append(
                        {
                            "game_idx": len(games),
                            "seed": int(seed) + batch_idx * eff_batch + i,
                            "winner_p0_code": w_code,
                            "outcome_rl": "W" if w_code > 0 else ("L" if w_code < 0 else "D"),
                            "end_round": int(term_r),
                            "terminal_tick": int(term_tk),
                            "terminal_time_s": round(float(term_t), 2),
                            "killing_threat": p1_thr if w_code > 0 else p0_thr,
                            "loser_defense": p1_def if w_code > 0 else p0_def,
                            "winner_defense": p0_def if w_code > 0 else p1_def,
                            "telemetry": tel,
                        }
                    )
                    finished[i] = True
                else:
                    if dt_i > 1 and prev_snaps[i] is not None:
                        replay_sleep_steps_lossless(replayer, prev_snaps[i], act_tup, bool(aw_bool[i]), dt_i, trackers[i])

            if done_mask.any():
                h[:, torch.from_numpy(done_mask).to(device), :] = 0.0

        remaining -= take
        batch_idx += 1

    elapsed_s = time.perf_counter() - t0
    agg = aggregate_matchup(games, meta_a["label"], bot_mode, bot_name, map_slug, seed, elapsed_s)
    return {"summary": agg, "games": games}


def aggregate_matchup(
    games: List[Dict[str, Any]],
    rl_label: str,
    bot_mode: int,
    bot_name: str,
    map_slug: str,
    seed: int,
    elapsed_s: float,
) -> Dict[str, Any]:
    n = len(games)
    w_rl = sum(1 for g in games if g["winner_p0_code"] > 0)
    d_cnt = sum(1 for g in games if g["winner_p0_code"] == 0)
    l_rl = sum(1 for g in games if g["winner_p0_code"] < 0)

    sc_rl = w_rl + 0.5 * d_cnt
    p_rl, lo_rl, hi_rl = wilson_ci(sc_rl, n)

    sc_bot = l_rl + 0.5 * d_cnt
    p_bot, lo_bot, hi_bot = wilson_ci(sc_bot, n)

    rounds = [g["end_round"] for g in games]
    r_hist_w = dict(sorted(collections.Counter(g["end_round"] for g in games if g["winner_p0_code"] > 0).items()))
    r_hist_l = dict(sorted(collections.Counter(g["end_round"] for g in games if g["winner_p0_code"] < 0).items()))
    r_hist_d = dict(sorted(collections.Counter(g["end_round"] for g in games if g["winner_p0_code"] == 0).items()))

    def _mean(vals: Sequence[float]) -> float:
        return round(sum(vals) / len(vals), 3) if vals else 0.0

    def _pct(cnt: int, denom: int) -> float:
        return round(100.0 * cnt / denom, 2) if denom > 0 else 0.0

    tels = [g["telemetry"] for g in games]
    r14_tels = [t for t in tels if t["reached_r14"]]
    r15_tels = [t for t in tels if t["reached_r15"]]
    r16_tels = [t for t in tels if t["reached_r16"]]
    r17_tels = [t for t in tels if t["reached_r17"]]
    r18_tels = [t for t in tels if t["reached_r18"]]
    r20_tels = [t for t in tels if t["reached_r20"]]
    r22_tels = [t for t in tels if t["reached_r22"]]
    r25_tels = [t for t in tels if t["reached_r25"]]
    r26_tels = [t for t in tels if t["reached_r26"]]

    rl_losses = [g for g in games if g["winner_p0_code"] < 0]
    bot_losses = [g for g in games if g["winner_p0_code"] > 0]

    # R8-R10 / R9-R10 bot death forensics
    bot_losses_r8_10 = [g for g in bot_losses if 8 <= g["end_round"] <= 10]
    bot_losses_r9_10 = [g for g in bot_losses if 9 <= g["end_round"] <= 10]
    bot_losses_r9_10_white = [g for g in bot_losses_r9_10 if g["killing_threat"].get("original_layer") == "White"]
    bot_losses_tb3_all = [g for g in bot_losses if g["loser_defense"]["TB_left"] >= 3]
    bot_losses_r9_10_tb3 = [g for g in bot_losses_r9_10 if g["loser_defense"]["TB_left"] >= 3]

    # R13-R17 2nd-wave forensics
    bot_losses_r13 = [g for g in bot_losses if g["end_round"] == 13]
    bot_losses_r14_16 = [g for g in bot_losses if 14 <= g["end_round"] <= 16]
    bot_losses_r14_16_sent = [g for g in bot_losses_r14_16 if g["killing_threat"].get("source") == "Sent"]
    bot_losses_r14_16_rainbow = [
        g for g in bot_losses_r14_16_sent if g["killing_threat"].get("original_layer") in ("Rainbow", "RegrowRainbow", "Ceramic")
    ]
    bot_losses_r17p = [g for g in bot_losses if g["end_round"] >= 17]

    # R18-R20 / R19-R20 AI-leak & unspent-TB forensics
    bot_losses_r19_20 = [g for g in bot_losses if 19 <= g["end_round"] <= 20]
    bot_losses_r19_20_ai = [g for g in bot_losses_r19_20 if g["killing_threat"].get("source") == "AI"]
    bot_losses_r19_20_ai_ods0 = [
        g for g in bot_losses_r19_20_ai if g["telemetry"]["end_ods"] == 0 and g["telemetry"]["end_gz"] == 0
    ]
    bot_losses_r19_20_ai_unspent_tb = [
        g for g in bot_losses_r19_20_ai if g["loser_defense"]["TB_left"] >= 1
    ]
    bot_losses_r19_20_ai_ods0_unspent_tb = [
        g
        for g in bot_losses_r19_20_ai
        if g["telemetry"]["end_ods"] == 0 and g["telemetry"]["end_gz"] == 0 and g["loser_defense"]["TB_left"] >= 1
    ]
    bot_losses_r18_20 = [g for g in bot_losses if 18 <= g["end_round"] <= 20]
    bot_losses_r18_20_ai = [g for g in bot_losses_r18_20 if g["killing_threat"].get("source") == "AI"]
    bot_losses_r18_20_ai_unspent_tb = [
        g for g in bot_losses_r18_20_ai if g["loser_defense"]["TB_left"] >= 1
    ]
    bot_losses_all_ai = [g for g in bot_losses if g["killing_threat"].get("source") == "AI"]
    bot_losses_all_ai_unspent_tb = [
        g for g in bot_losses_all_ai if g["loser_defense"]["TB_left"] >= 1
    ]

    # Sub-BRF Path-2 farm invariant
    sub_brf_p2_games = sum(1 for t in tels if t["sub_brf_p2_violation_cnt"] > 0)
    sub_brf_p2_events = sum(t["sub_brf_p2_violation_cnt"] for t in tels)
    valid_brf_p2_games = sum(1 for t in tels if t["saw_valid_brf_p2"])

    r26_bot_losses = [g for g in bot_losses if g["end_round"] >= 26]
    r26_bot_ai_losses = [g for g in r26_bot_losses if g["killing_threat"].get("source") == "AI"]
    r26_ai_never_gz = sum(1 for g in r26_bot_ai_losses if not g["telemetry"]["r26_ever_gz"])

    def _killing_sig_counts(sub: List[Dict[str, Any]]) -> Dict[str, int]:
        c: Dict[str, int] = collections.Counter()
        for g in sub:
            kt = g["killing_threat"]
            flags = []
            if kt.get("boosted"):
                flags.append("BB")
            if kt.get("camo"):
                flags.append("C")
            if kt.get("regrow"):
                flags.append("R")
            fstr = f"[{'/'.join(flags)}] " if flags else ""
            c[f"{fstr}{kt.get('source')}:{kt.get('original_layer')}->{kt.get('layer')}"] += 1
        return dict(c.most_common(12))

    tb_r13_vals = [t["bot_tb_left_at_r13_0"] for t in tels if t["bot_tb_left_at_r13_0"] is not None]
    tb_r13_dist = dict(sorted(collections.Counter(tb_r13_vals).items()))
    r14_start_f_vals = [t["bot_r14_start_farms"] for t in tels if t["bot_r14_start_farms"] is not None]
    r14_end_f_vals = [t["bot_r14_end_farms"] for t in tels if t["bot_r14_end_farms"] is not None]
    r15_start_f_vals = [t["bot_r15_start_farms"] for t in tels if t["bot_r15_start_farms"] is not None]

    return {
        "rl_label": rl_label,
        "bot_mode": bot_mode,
        "bot_name": bot_name,
        "map": map_slug,
        "seed": seed,
        "n_games": n,
        "seat": "P0_RL_vs_P1_RustBot",
        "seat_skew_pp": None,
        "seat_note": "seat_skew_pp = N/A (P0-only Rust bot API)",
        "elapsed_s": round(elapsed_s, 1),
        "rl_wdl": f"{w_rl}-{d_cnt}-{l_rl}",
        "rl_wr_pct": round(p_rl * 100.0, 2),
        "rl_ci95_pct": [round(lo_rl * 100.0, 2), round(hi_rl * 100.0, 2)],
        "bot_wdl": f"{l_rl}-{d_cnt}-{w_rl}",
        "bot_wr_pct": round(p_bot * 100.0, 2),
        "bot_ci95_pct": [round(lo_bot * 100.0, 2), round(hi_bot * 100.0, 2)],
        "avg_end_round": _mean(rounds),
        "median_end_round": round(statistics.median(rounds), 1) if rounds else 0.0,
        "max_end_round": max(rounds) if rounds else 0,
        "r11p_pct": _pct(sum(1 for t in tels if t["reached_r11"]), n),
        "r13p_pct": _pct(sum(1 for t in tels if t["reached_r13"]), n),
        "r14p_pct": _pct(len(r14_tels), n),
        "r15p_pct": _pct(len(r15_tels), n),
        "r16p_pct": _pct(len(r16_tels), n),
        "r17p_pct": _pct(len(r17_tels), n),
        "r18p_pct": _pct(len(r18_tels), n),
        "r20p_pct": _pct(len(r20_tels), n),
        "r22p_pct": _pct(len(r22_tels), n),
        "r25p_pct": _pct(len(r25_tels), n),
        "r26p_pct": _pct(len(r26_tels), n),
        "round_hist_rl_W": r_hist_w,
        "round_hist_rl_L": r_hist_l,
        "round_hist_D": r_hist_d,
        "sub_brf_p2_invariant": {
            "violation_games": sub_brf_p2_games,
            "violation_events": sub_brf_p2_events,
            "valid_brf_p2_games": valid_brf_p2_games,
        },
        "bot_r18_20_ai": {
            "bot_losses_total": len(bot_losses),
            "bot_losses_r19_20": len(bot_losses_r19_20),
            "bot_losses_r19_20_ai": len(bot_losses_r19_20_ai),
            "bot_losses_r19_20_ai_ods0": len(bot_losses_r19_20_ai_ods0),
            "bot_losses_r19_20_ai_unspent_tb": len(bot_losses_r19_20_ai_unspent_tb),
            "bot_losses_r19_20_ai_ods0_unspent_tb": len(bot_losses_r19_20_ai_ods0_unspent_tb),
            "bot_losses_r18_20": len(bot_losses_r18_20),
            "bot_losses_r18_20_ai": len(bot_losses_r18_20_ai),
            "bot_losses_r18_20_ai_unspent_tb": len(bot_losses_r18_20_ai_unspent_tb),
            "bot_losses_all_ai": len(bot_losses_all_ai),
            "bot_losses_all_ai_unspent_tb": len(bot_losses_all_ai_unspent_tb),
            "r18p_ods_present_pct": _pct(sum(1 for t in r18_tels if t["r18p_ods_present"]), len(r18_tels)),
            "r18p_ods13_present_pct": _pct(sum(1 for t in r18_tels if t["r18p_ods13_present"]), len(r18_tels)),
            "tb_used_r18_20_avg": _mean([t["tb_used_r18_20"] for t in r18_tels]),
            "smfc_resell_r18_20_pct": _pct(sum(1 for t in r18_tels if t["smfc_resell_r18_20"] > 0), len(r18_tels)),
            "killing_sigs_r19_20_bot_loss": _killing_sig_counts(bot_losses_r19_20),
        },
        "bot_r14_17_wave2": {
            "bot_deaths_r13": len(bot_losses_r13),
            "bot_deaths_r14_16": len(bot_losses_r14_16),
            "bot_deaths_r14_16_sent": len(bot_losses_r14_16_sent),
            "bot_deaths_r14_16_rainbow_ceram": len(bot_losses_r14_16_rainbow),
            "bot_deaths_r17p": len(bot_losses_r17p),
            "r14_17_reached_n": len(r14_tels),
            "atomic_smfc_resell_r14_17_games": sum(1 for t in r14_tels if t["atomic_smfc_resell_r14_17"] > 0),
            "atomic_smfc_resell_r14_17_pct": _pct(
                sum(1 for t in r14_tels if t["atomic_smfc_resell_r14_17"] > 0), len(r14_tels)
            ),
            "atomic_smfc_resell_r14_17_avg": _mean([t["atomic_smfc_resell_r14_17"] for t in r14_tels]),
            "cd_smfc_sold_r14_17_pct": _pct(sum(1 for t in r14_tels if t["cd_smfc_sold_r14_17"] > 0), len(r14_tels)),
            "smfc_activations_r13_17_avg": _mean([t["smfc_activations_r13_17"] for t in tels]),
            "smfc_activations_r14_17_avg": _mean([t["smfc_activations_r14_17"] for t in r14_tels]),
            "r14_17_ods_built_pct": _pct(sum(1 for t in r14_tels if t["r14_17_ods_built"]), len(r14_tels)),
            "r14_17_ods13_built_pct": _pct(sum(1 for t in r14_tels if t["r14_17_ods13_built"]), len(r14_tels)),
            "r14_17_ods13_after_smfc_pct": _pct(
                sum(1 for t in r14_tels if t["r14_17_ods13_after_smfc"]), len(r14_tels)
            ),
            "peak_trip_r14_17_avg": _mean([t["peak_trip_r14_17"] for t in r14_tels]),
            "trip_ge3_r14_17_pct": _pct(sum(1 for t in r14_tels if t["peak_trip_r14_17"] >= 3), len(r14_tels)),
            "trip_ge4_r14_17_pct": _pct(sum(1 for t in r14_tels if t["peak_trip_r14_17"] >= 4), len(r14_tels)),
            "killing_sigs_r14_16_bot_loss": _killing_sig_counts(bot_losses_r14_16),
        },
        "bot_r8_10": {
            "bot_deaths_r8_10": len(bot_losses_r8_10),
            "bot_deaths_r8_10_pct": _pct(len(bot_losses_r8_10), n),
            "bot_deaths_r9_10": len(bot_losses_r9_10),
            "bot_deaths_r9_10_pct": _pct(len(bot_losses_r9_10), n),
            "bot_deaths_r9_10_white": len(bot_losses_r9_10_white),
            "bot_deaths_tb3_all": len(bot_losses_tb3_all),
            "bot_deaths_r9_10_tb3": len(bot_losses_r9_10_tb3),
            "bot_tb_used_r8_10_pct": _pct(sum(1 for t in tels if t["bot_tb_used_r8_10"] > 0), n),
            "bot_tb_used_r8_10_avg": _mean([t["bot_tb_used_r8_10"] for t in tels]),
            "bot_trip_ge3_r8_10_pct": _pct(sum(1 for t in tels if t["peak_trip_r8_10"] >= 3), n),
            "bot_loss_tb_left_avg": _mean([g["loser_defense"]["TB_left"] for g in bot_losses]),
            "bot_loss_tb_dist": dict(sorted(collections.Counter(g["loser_defense"]["TB_left"] for g in bot_losses).items())),
        },
        "bot_h6": {
            "peak_f20": _mean([t["peak_f20"] for t in tels]),
            "peak_f20_ge2_pct": _pct(sum(1 for t in tels if t["peak_f20"] >= 2), n),
            "ods_built_pct": _pct(sum(1 for t in tels if t["ever_ods"]), n),
            "ods13_built_pct": _pct(sum(1 for t in tels if t["ever_ods13"]), n),
            "r11_15_ods_built_pct": _pct(sum(1 for t in tels if t["r11_15_ods_built"]), n),
            "tb_left_at_r13_0_n": len(tb_r13_vals),
            "tb_left_at_r13_0_avg": _mean(tb_r13_vals),
            "tb_ge2_at_r13_0_pct": _pct(sum(1 for x in tb_r13_vals if x >= 2), len(tb_r13_vals)),
            "tb_left_at_r13_0_dist": tb_r13_dist,
            "r13_0_f_tot_avg": _mean([t["bot_r13_0_f_tot"] for t in tels if t["bot_r13_0_f_tot"] is not None]),
            "r13_0_trips_avg": _mean([t["bot_r13_0_trips"] for t in tels if t["bot_r13_0_trips"] is not None]),
            "r14_reached_n": len(r14_start_f_vals),
            "farms_kept_r14_start_avg": _mean(r14_start_f_vals),
            "farms_kept_r14_start_ge1_pct": _pct(sum(1 for x in r14_start_f_vals if x >= 1), len(r14_start_f_vals)),
            "farms_kept_r14_end_avg": _mean(r14_end_f_vals),
            "farms_kept_r14_end_ge1_pct": _pct(sum(1 for x in r14_end_f_vals if x >= 1), len(r14_end_f_vals)),
            "farms_kept_r15_start_avg": _mean(r15_start_f_vals),
            "peak_trip_r11_15": _mean([t["peak_trip_r11_15"] for t in tels]),
        },
        "bot_full": {
            "peak_f20": _mean([t["peak_f20"] for t in tels]),
            "peak_f30": _mean([t["peak_f30"] for t in tels]),
            "peak_f40": _mean([t["peak_f40"] for t in tels]),
            "peak_f42": _mean([t["peak_f42"] for t in tels]),
            "f30_ge1_pct": _pct(sum(1 for t in tels if t["peak_f30"] >= 1), n),
            "f30_ge2_pct": _pct(sum(1 for t in tels if t["peak_f30"] >= 2), n),
            "f40_ge1_pct": _pct(sum(1 for t in tels if t["peak_f40"] >= 1), n),
            "f42_ge1_pct": _pct(sum(1 for t in tels if t["peak_f42"] >= 1), n),
            "f42_ge1_cnt": sum(1 for t in tels if t["peak_f42"] >= 1),
            "peak_jugg": _mean([t["peak_jugg"] for t in tels]),
            "peak_trip": _mean([t["peak_trip"] for t in tels]),
            "peak_smfc": _mean([t["peak_smfc"] for t in tels]),
            "ods_pct": _pct(sum(1 for t in tels if t["ever_ods"]), n),
            "ods13_pct": _pct(sum(1 for t in tels if t["ever_ods13"]), n),
            "gz_pct": _pct(sum(1 for t in tels if t["ever_gz"]), n),
            "eco_suicide_pct": _pct(sum(1 for t in tels if t["eco_suicide_no_farm"]), n),
            "hit_zero_eco_pct": _pct(sum(1 for t in tels if t["hit_zero_eco"]), n),
            "sent_moab_pct": _pct(sum(1 for t in tels if t["sent_moab"] > 0), n),
            "sent_moab_avg": _mean([t["sent_moab"] for t in tels]),
            "sent_bfb_pct": _pct(sum(1 for t in tels if t["sent_bfb"] > 0), n),
            "sent_bfb_avg": _mean([t["sent_bfb"] for t in tels]),
            "sent_zomg_pct": _pct(sum(1 for t in tels if t["sent_zomg"] > 0), n),
            "sent_zomg_avg": _mean([t["sent_zomg"] for t in tels]),
        },
        "bot_r20p": {
            "n": len(r20_tels),
            "peak_f20": _mean([t["r20_peak_f20"] for t in r20_tels]),
            "peak_f30": _mean([t["r20_peak_f30"] for t in r20_tels]),
            "f30_ge1_pct": _pct(sum(1 for t in r20_tels if t["r20_peak_f30"] >= 1), len(r20_tels)),
            "f30_ge2_pct": _pct(sum(1 for t in r20_tels if t["r20_peak_f30"] >= 2), len(r20_tels)),
            "peak_f40": _mean([t["r20_peak_f40"] for t in r20_tels]),
            "peak_f42": _mean([t["r20_peak_f42"] for t in r20_tels]),
            "f42_ge1_cnt": sum(1 for t in r20_tels if t["r20_peak_f42"] >= 1),
            "f42_ge1_pct": _pct(sum(1 for t in r20_tels if t["r20_peak_f42"] >= 1), len(r20_tels)),
        },
        "bot_r26p": {
            "n": len(r26_tels),
            "gz_pct_of_r26p": _pct(sum(1 for t in r26_tels if t["r26_ever_gz"]), len(r26_tels)),
            "r26_ai_losses": len(r26_bot_ai_losses),
            "r26_ai_never_gz_cnt": r26_ai_never_gz,
        },
        "p0_profile": {
            "p0_peak_f20": _mean([t["p0_peak_f20"] for t in tels]),
            "p0_peak_f30": _mean([t["p0_peak_f30"] for t in tels]),
            "p0_peak_f42": _mean([t["p0_peak_f42"] for t in tels]),
            "p0_peak_smfc": _mean([t["p0_peak_smfc"] for t in tels]),
            "p0_max_eco": _mean([t["p0_max_eco"] for t in tels]),
        },
        "killing_threats_on_rl_loss": _killing_sig_counts(rl_losses),
        "killing_threats_on_bot_loss": _killing_sig_counts(bot_losses),
        "sample_traces": [
            {
                "game_idx": g["game_idx"],
                "outcome_rl": g["outcome_rl"],
                "end_round": g["end_round"],
                "killing_threat": g["killing_threat"],
                "loser_tb_left": g["loser_defense"]["TB_left"],
                "end_ods": g["telemetry"]["end_ods"],
                "end_ods13": g["telemetry"]["end_ods13"],
                "end_trips": g["telemetry"]["end_trips"],
                "end_smfc": g["telemetry"]["end_smfc"],
                "atomic_smfc_resell_r14_17": g["telemetry"]["atomic_smfc_resell_r14_17"],
                "peak_f20": g["telemetry"]["peak_f20"],
                "peak_f30": g["telemetry"]["peak_f30"],
                "peak_f42": g["telemetry"]["peak_f42"],
                "trace_rounds": g["telemetry"]["trace_rounds"],
                "trace_events": g["telemetry"]["trace_events"],
            }
            for g in games[:12]
            if g["telemetry"]["trace_rounds"] is not None
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=20)
    ap.add_argument("--out-dir", default="logs/offside_stage3_verify")
    args = ap.parse_args()

    if torch.cuda.is_available():
        raise RuntimeError("SAFETY ABORT: CUDA is visible! Must be strictly CPU-only.")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")
    sim2real_mask = build_sim2real_obs_mask(V5_OBS_DIM, device, torch.float32)

    offside_hash = str(btdb_env.sim_hash("data", ["data/maps/offside.toml"]))
    print(f"[{_utc_now()}] CPU-only verified (CUDA={torch.cuda.is_available()}, threads={torch.get_num_threads()})")
    print(f"  SIM_PHYSICS_VERSION={btdb_env.SIM_PHYSICS_VERSION} | V5_MASK_VERSION={btdb_env.V5_MASK_VERSION}")
    print(f"  offside sim_hash={offside_hash}", flush=True)

    CKPTS = {
        "farm_s1_macro_u1200": "checkpoints_offside_farm_s2/farm_s1_macro/ckpt_u1200.pt",
        "farm_s2_combat_u1000": "checkpoints_offside_farm_s2/farm_s2_combat/ckpt_u1000.pt",
        "exp_farm2_cross": "checkpoints_offside_farm_s2/exp_farm2_cross/latest.pt",
        "v3_s1_u300": "checkpoints_r12_qre_psro/seed_v5_pool/v3_s1_u300.pt",
        "track1_u500": "checkpoints_offside_farm/track1_ppo/ckpt_u500.pt",
    }
    for k, p in CKPTS.items():
        if not Path(p).is_file():
            raise FileNotFoundError(f"Missing checkpoint for {k}: {p}")

    model_cache: Dict[str, Tuple[Any, Dict[str, Any]]] = {}

    def get_model(name: str) -> Tuple[Any, Dict[str, Any]]:
        if name not in model_cache:
            m, meta = _load_ckpt_with_meta(CKPTS[name], device, torch.float32, offside_hash, allow_hash_mismatch=True)
            meta["label"] = name
            model_cache[name] = (m, meta)
        return model_cache[name]

    matchups = [
        ("check1_r19_20_ai", "farm_s1_macro_u1200", "offside", "data/maps/offside.toml", 228614),
        ("check2_r19_20_ai", "farm_s2_combat_u1000", "offside", "data/maps/offside.toml", 228614),
        ("check3_wave2_r14_16", "exp_farm2_cross", "offside", "data/maps/offside.toml", 228614),
        ("check4a_reg_h6", "v3_s1_u300", "offside", "data/maps/offside.toml", 228614),
        ("check4b_reg_whites", "track1_u500", "offside", "data/maps/offside.toml", 228614),
    ]

    summaries: Dict[str, Any] = {
        "timestamp_utc": _utc_now(),
        "env": {
            "SIM_PHYSICS_VERSION": str(btdb_env.SIM_PHYSICS_VERSION),
            "V5_MASK_VERSION": str(btdb_env.V5_MASK_VERSION),
            "offside_sim_hash": offside_hash,
        },
        "global_invariants": {
            "total_games": 0,
            "sub_brf_p2_violation_games": 0,
            "sub_brf_p2_violation_events": 0,
            "valid_brf_p2_games": 0,
        },
        "results": {},
    }

    for tag, mname, mslug, mpath, seed in matchups:
        key = f"{tag}_{mname}_{mslug}"
        out_path = out_dir / f"{key}.json"
        m, meta = get_model(mname)
        print(
            f"\n[{_utc_now()}] Running {key}: {mname} vs DfaReferenceBot (mode=26) on {mslug} ({args.games}g, seed={seed}) ...",
            flush=True,
        )
        res = eval_matchup(
            model_a=m,
            meta_a=meta,
            map_slug=mslug,
            map_path=mpath,
            n_games=args.games,
            batch_size=args.batch_size,
            seed=seed,
            device=device,
            sim2real_mask=sim2real_mask,
            trace_first_k=12,
        )
        s = res["summary"]
        r8 = s["bot_r8_10"]
        h6 = s["bot_h6"]
        bf = s["bot_full"]
        r18 = s["bot_r18_20_ai"]
        w2 = s["bot_r14_17_wave2"]
        inv = s["sub_brf_p2_invariant"]

        summaries["global_invariants"]["total_games"] += s["n_games"]
        summaries["global_invariants"]["sub_brf_p2_violation_games"] += inv["violation_games"]
        summaries["global_invariants"]["sub_brf_p2_violation_events"] += inv["violation_events"]
        summaries["global_invariants"]["valid_brf_p2_games"] += inv["valid_brf_p2_games"]

        print(
            f"  DONE in {s['elapsed_s']}s | RL={s['rl_wdl']} ({s['rl_wr_pct']}% {s['rl_ci95_pct']}) | "
            f"Bot={s['bot_wdl']} ({s['bot_wr_pct']}% {s['bot_ci95_pct']}) | "
            f"AvgR={s['avg_end_round']} MaxR={s['max_end_round']} | R18+={s['r18p_pct']}% R20+={s['r20p_pct']}% R22+={s['r22p_pct']}%",
            flush=True,
        )
        print(
            f"    R19-20 AI: bot_loss={r18['bot_losses_r19_20']} AI={r18['bot_losses_r19_20_ai']} "
            f"(ODS=0:{r18['bot_losses_r19_20_ai_ods0']}, unspentTB:{r18['bot_losses_r19_20_ai_unspent_tb']}, "
            f"ODS0&TB>0:{r18['bot_losses_r19_20_ai_ods0_unspent_tb']}) | AllAI_unspentTB={r18['bot_losses_all_ai_unspent_tb']}/{r18['bot_losses_all_ai']} | "
            f"ODS={bf['ods_pct']}% (1-3:{bf['ods13_pct']}%, R18+:{r18['r18p_ods_present_pct']}%)",
            flush=True,
        )
        print(
            f"    Wave2 R14-17: deaths(R13={w2['bot_deaths_r13']}, R14-16={w2['bot_deaths_r14_16']} [Sent={w2['bot_deaths_r14_16_sent']}]) | "
            f"AtomicSMFCResell={w2['atomic_smfc_resell_r14_17_pct']}% ({w2['atomic_smfc_resell_r14_17_games']}/{w2['r14_17_reached_n']}) "
            f"CDSmfcSold={w2['cd_smfc_sold_r14_17_pct']}% | R14-17 ODS13={w2['r14_17_ods13_built_pct']}% | "
            f"TripsR14-17={w2['peak_trip_r14_17_avg']} (>=3:{w2['trip_ge3_r14_17_pct']}%, >=4:{w2['trip_ge4_r14_17_pct']}%)",
            flush=True,
        )
        print(
            f"    Farms/H6/Reg: Peak 2-0+={bf['peak_f20']} 3-0+={bf['peak_f30']} 4-2={bf['peak_f42']} (cnt={bf['f42_ge1_cnt']}) | "
            f"TB@R13.0={h6['tb_left_at_r13_0_avg']} (>=2:{h6['tb_ge2_at_r13_0_pct']}%) | "
            f"R9-10WhiteDeaths={r8['bot_deaths_r9_10_white']}/{s['n_games']} | "
            f"SubBRF_P2_Violations={inv['violation_events']} (valid_BRF_P2_games={inv['valid_brf_p2_games']})",
            flush=True,
        )
        out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        summaries["results"][key] = s

    agg_path = out_dir / "summary_stage3.json"
    agg_path.write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    gi = summaries["global_invariants"]
    print(
        f"\n[{_utc_now()}] GLOBAL INVARIANT ({gi['total_games']}g): "
        f"sub-BRF (tier1 < 4) Path-2 farm violations = {gi['sub_brf_p2_violation_events']} events across {gi['sub_brf_p2_violation_games']} games "
        f"(valid 4-2 BRF P2 seen in {gi['valid_brf_p2_games']} games)",
        flush=True,
    )
    print(f"[{_utc_now()}] Saved summary -> {agg_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
