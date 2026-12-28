"""
Offside-Farm Stage-0A Rust Bots Empirical Verification (`3a52229`) — Strictly CPU-only.

Verifies:
  Part 1: Offside H6 R11-R14 Hardening of DfaReferenceBot (mode=26, 40g each on offside)
    vs v3_s1_u300, r16_s1_gen, r17_s2_jugg_def, r17_s4_jugg_macro, exp_r16_self, r14_s2_jugg
  Part 2: R20+ Farm-Outscale Closing Verification (mode=26, 40g each)
    2.1 battle_park unlocked vs r16_s1_gen & r15_s1_gen (exact seeds matching R17 Stage-0A)
    2.2 offside under R1-R19 RandLock (until_round=20) vs r16_s1_gen & r17_s2_jugg_def,
        plus 40g DfaRef-vs-DfaRef mirror on offside (unlocked)
  Part 3: Short-Map Hardened R13AllOutPunisherBot (mode=32, 40g each on offside)
    vs r17_s2_jugg_def, r16_s1_gen, r16_s4_early, r14_s2_jugg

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
from rl.rand_lock import resolve_rand_lock_action_indices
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
    jugg = jugg42 = trip = trip23 = smfc = 0
    ods = gz = gz_ready = 0
    for t in p.get("towers", []):
        kind = str(t.get("kind", ""))
        p1 = int(t.get("path1", 0))
        p2 = int(t.get("path2", 0))
        if kind == "BananaFarm":
            f_tot += 1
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
        elif kind == "MonkeyAce":
            if p2 == 3:
                ods += 1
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
        "jugg": jugg,
        "jugg42": jugg42,
        "trip": trip,
        "trip23": trip23,
        "smfc": smfc,
        "ods": ods,
        "gz": gz,
        "gz_ready": gz_ready,
        "cash": float(p.get("cash", 0.0)),
        "eco": float(p.get("eco", 0.0)),
        "bb_left": int(p.get("bloon_boosts_left", 0)),
        "tb_left": int(p.get("tower_boosts_left", 0)),
        "spikes_left": int(p.get("spikes_left", 0)),
        "tower_sig": tower_sig,
    }


class GameTelemetryTracker:
    """Lossless per-game telemetry tracker for DfaReferenceBot (mode=26) and R13AllOutPunisherBot (mode=32)."""

    def __init__(self, bot_mode: int, record_trace: bool = False) -> None:
        self.bot_mode = int(bot_mode)
        self.record_trace = bool(record_trace)

        # P0 (RL or mirror P0) metrics
        self.p0_peak_f20 = 0
        self.p0_peak_f30 = 0
        self.p0_peak_f40 = 0
        self.p0_peak_f42 = 0
        self.p0_peak_smfc = 0
        self.p0_peak_trip = 0
        self.p0_max_eco = 0.0
        self.p0_r26_peak_smfc = 0
        self.p0_r26_max_eco = 0.0
        self.p0_r13_snap: Optional[Dict[str, Any]] = None

        # P1 (Rust Bot) full-game metrics
        self.peak_f20 = 0
        self.peak_f30 = 0
        self.peak_f40 = 0
        self.peak_f42 = 0
        self.peak_jugg = 0
        self.peak_trip = 0
        self.peak_trip_r11_15 = 0
        self.peak_smfc = 0
        self.ever_ods = False
        self.r11_15_ods_built = False
        self.ever_gz = False
        self.min_eco = 1e9
        self.end_eco = 0.0
        self.hit_zero_eco = False
        self.eco_suicide_no_farm = False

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
        self.reached_r14 = False
        self.reached_r15 = False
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

        # Zombie 0-0 farm streak on R20+ (cash >= 1600)
        self._zombie_00_cur = 0.0
        self.r20_max_zombie_00_s = 0.0

        # R26+ freeze / idle streak (cash >= 4000 and no tower/send/boost/ability activity)
        self._r26_idle_cur = 0.0
        self.r26_max_freeze_s = 0.0

        # Exact send counts & timings from lossless send_cooldowns diffs (cd >= 5s)
        # AND lossless p0.sent_groups_history (catches FastCooldownMoab/Bfb/Zomg with cd=1s < 5s!)
        self.send_counts: Dict[str, int] = collections.Counter()
        self.r13_15_send_counts: Dict[str, int] = collections.Counter()
        self.r18_19_send_counts: Dict[str, int] = collections.Counter()
        self.r22p_fc_moab_count = 0
        self._seen_hist_keys: set[Tuple[int, int]] = set()
        self.hist_moab_total = 0
        self.hist_bfb_total = 0
        self.hist_zomg_reg_total = 0
        self.hist_fc_zomg_total = 0
        self.hist_r22p_moab_total = 0
        self.r13_15_bb_used = 0
        self.r18_19_bb_used = 0
        self.r13_15_sells = 0
        self.r13_first_send_round: Optional[int] = None
        self.r13_first_send_elapsed_s: Optional[float] = None
        self.first_brf_round: Optional[int] = None
        self.first_brf_time_s: Optional[float] = None
        self.first_zomg_round: Optional[int] = None
        self.first_zomg_time_s: Optional[float] = None
        self.first_bfb_round: Optional[int] = None

        # Distinct sent bloon signatures on P0's track (for mode=32 variant classification)
        self._seen_sent_bloon_ids: set[int] = set()
        self.p0_seen_sent_sigs_r13_15: Dict[str, int] = collections.Counter()
        self.p0_seen_sent_sigs_r18_19: Dict[str, int] = collections.Counter()

        # R13AllOutPunisherBot safe floor tracking (R13.0-R15.99)
        self.bot_r13_start_jugg: Optional[int] = None
        self.bot_r13_start_jugg42: Optional[int] = None
        self.bot_r13_start_trip: Optional[int] = None
        self.bot_r13_start_trip23: Optional[int] = None
        self.bot_reached_floor_by_r13_15 = False
        self.bot_reached_exact_42_23_floor = False
        self.bot_ever_had_jugg = False
        self.bot_sold_jugg = False
        self.bot_floor_breached_r13_15_trip_or_smfc = False
        self.bot_floor_breached_r13_15_strict_trip = False
        self.bot_min_jugg_after_floor = 99
        self.bot_min_trip_plus_smfc_after_floor = 99

        self._prev_st: Optional[Dict[str, Any]] = None
        self._prev_bot: Optional[Dict[str, Any]] = None
        self._prev_time_s: Optional[float] = None

        self.trace_rounds: Dict[int, Dict[str, Any]] = {}
        self.trace_events: List[str] = []

    def update(self, st: Dict[str, Any]) -> None:
        rnd = int(st.get("round", 1))
        t_s = float(st.get("time_s", 0.0))
        rel_s = float(st.get("round_elapsed_s", 0.0))
        dt_s = max(0.0, t_s - self._prev_time_s) if self._prev_time_s is not None else 0.0

        p0 = st["players"][0]
        p1 = st["players"][1]

        # --- P0 tracking ---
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
        if rnd >= 26:
            if b0["smfc"] > self.p0_r26_peak_smfc:
                self.p0_r26_peak_smfc = b0["smfc"]
            if b0["eco"] > self.p0_r26_max_eco:
                self.p0_r26_max_eco = b0["eco"]
        if rnd >= 13 and self.p0_r13_snap is None:
            d0 = extract_defense_state(p0)
            self.p0_r13_snap = {
                "round": rnd,
                "elapsed_s": round(rel_s, 2),
                "Jugg": d0["Jugg"],
                "Spult": d0["Spult"],
                "Trip": d0["Trip"],
                "Trip23": b0["trip23"],
                "Farms_20p": b0["f20p"],
                "cash": round(b0["cash"], 1),
                "eco": round(b0["eco"], 1),
                "TB_left": d0["TB_left"],
                "ZERO_LEAD_POP": d0["ZERO_LEAD_POP"],
                "ZERO_CAMO_DETECT": d0["ZERO_CAMO_DETECT"],
            }

        # Distinct sent bloons on P0 track (for R13-15 & R18-19 signatures)
        for bl in p0.get("bloons", []):
            if not bool(bl.get("is_sent", False)):
                continue
            bid = int(bl.get("id", -1))
            if bid in self._seen_sent_bloon_ids:
                continue
            self._seen_sent_bloon_ids.add(bid)
            cur_k = str(bl.get("kind", "Unknown"))
            ok = str(bl.get("original_kind", cur_k))
            camo = bool(bl.get("camo", False))
            regrow = bool(bl.get("regrow", False))
            sr = int(bl.get("spawn_round", rnd))
            sig = f"{'C' if camo else ''}{'R' if regrow else ''}{ok}"
            if 13 <= sr <= 15:
                self.p0_seen_sent_sigs_r13_15[sig] += 1
            elif 18 <= sr <= 19:
                self.p0_seen_sent_sigs_r18_19[sig] += 1

        # --- P1 (Bot) board tracking ---
        b1 = _extract_board_counts(p1)

        # Lossless blimp send tracking via p0.sent_groups_history (10s rolling window; catches BOTH
        # cd>=5s regular Moab/Bfb/Zomg AND cd=1s FastCooldownMoab/FastCooldownBfb/FastCooldownZomg!)
        for ts_g, cost_g in p0.get("sent_groups_history", []):
            c_int = int(round(float(cost_g)))
            key_g = (int(round(float(ts_g) * 1000.0)), c_int)
            if key_g in self._seen_hist_keys:
                continue
            self._seen_hist_keys.add(key_g)
            if c_int == 1500:
                self.hist_moab_total += 1
                if rnd >= 22:
                    self.hist_r22p_moab_total += 1
            elif c_int == 2500:
                self.hist_bfb_total += 1
                if self.first_bfb_round is None:
                    self.first_bfb_round = rnd
                if b1["eco"] < 150.0 and b1["f40p"] == 0 and b1["f30p"] == 0:
                    self.eco_suicide_no_farm = True
                if self.record_trace:
                    self.trace_events.append(
                        f"R{rnd} t={t_s:.1f}s: SENT BFB/fc_bfb ($2500, cash=${b1['cash']:.0f} f40={b1['f40p']} f30={b1['f30p']} eco={b1['eco']:.0f})"
                    )
            elif c_int == 9000:
                self.hist_zomg_reg_total += 1
                if self.first_zomg_round is None:
                    self.first_zomg_round = rnd
                    self.first_zomg_time_s = round(t_s, 2)
                if self.record_trace:
                    self.trace_events.append(
                        f"R{rnd} t={t_s:.1f}s: SENT Zomg ($9000, cash=${b1['cash']:.0f} f40={b1['f40p']} f30={b1['f30p']} eco={b1['eco']:.0f})"
                    )
            elif c_int == 10000:
                self.hist_fc_zomg_total += 1
                if self.first_zomg_round is None:
                    self.first_zomg_round = rnd
                    self.first_zomg_time_s = round(t_s, 2)
                if self.record_trace:
                    self.trace_events.append(
                        f"R{rnd} t={t_s:.1f}s: SENT FastCooldownZomg ($10000, cash=${b1['cash']:.0f} f40={b1['f40p']} f30={b1['f30p']} eco={b1['eco']:.0f})"
                    )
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
                        f"R{rnd} t={t_s:.1f}s: BRF#{b1['f40p']} built (4-2={b1['f42']}, cash=${b1['cash']:.0f} eco={b1['eco']:.0f})"
                    )
        if b1["f42"] > self.peak_f42:
            self.peak_f42 = b1["f42"]
        if b1["jugg"] > self.peak_jugg:
            self.peak_jugg = b1["jugg"]
        if b1["trip"] > self.peak_trip:
            self.peak_trip = b1["trip"]
        if 11 <= rnd <= 15 and b1["trip"] > self.peak_trip_r11_15:
            self.peak_trip_r11_15 = b1["trip"]
        if b1["smfc"] > self.peak_smfc:
            self.peak_smfc = b1["smfc"]
        if b1["ods"] >= 1 or b1["gz"] >= 1:
            self.ever_ods = True
            if 11 <= rnd <= 15:
                self.r11_15_ods_built = True
        if b1["gz"] >= 1:
            self.ever_gz = True
        if b1["eco"] < self.min_eco:
            self.min_eco = b1["eco"]
        self.end_eco = b1["eco"]
        if b1["eco"] <= 0.1:
            self.hit_zero_eco = True

        # H6 R13.0 / R14 / R15 checkpoints
        if rnd >= 13 and self.bot_tb_left_at_r13_0 is None:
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
            if b1["f00"] >= 1 and b1["cash"] >= 1600.0:
                self._zombie_00_cur += dt_s
                if self._zombie_00_cur > self.r20_max_zombie_00_s:
                    self.r20_max_zombie_00_s = self._zombie_00_cur
            else:
                self._zombie_00_cur = 0.0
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

        # R13AllOutPunisherBot safe floor tracking (R13-R15)
        if b1["jugg"] >= 1:
            self.bot_ever_had_jugg = True
        elif self.bot_ever_had_jugg and 13 <= rnd <= 15:
            self.bot_sold_jugg = True

        if 13 <= rnd <= 15:
            if self.bot_r13_start_jugg is None:
                self.bot_r13_start_jugg = b1["jugg"]
                self.bot_r13_start_jugg42 = b1["jugg42"]
                self.bot_r13_start_trip = b1["trip"]
                self.bot_r13_start_trip23 = b1["trip23"]
            if b1["jugg"] >= 1 and (b1["trip"] + b1["smfc"]) >= 2:
                self.bot_reached_floor_by_r13_15 = True
            if b1["jugg42"] >= 1 and b1["trip23"] >= 2:
                self.bot_reached_exact_42_23_floor = True
            if self.bot_reached_floor_by_r13_15:
                if b1["jugg"] < self.bot_min_jugg_after_floor:
                    self.bot_min_jugg_after_floor = b1["jugg"]
                tps = b1["trip"] + b1["smfc"]
                if tps < self.bot_min_trip_plus_smfc_after_floor:
                    self.bot_min_trip_plus_smfc_after_floor = tps
                if b1["jugg"] < 1 or tps < 2:
                    self.bot_floor_breached_r13_15_trip_or_smfc = True
                if b1["jugg"] < 1 or b1["trip"] < 2:
                    self.bot_floor_breached_r13_15_strict_trip = True

        # --- Diff against previous snapshot ---
        bot_acted = False
        if self._prev_st is not None and self._prev_bot is not None:
            acts = _diff_bot_actions_between_snaps(self._prev_st, st, player_idx=1)
            if acts or b1["tower_sig"] != self._prev_bot["tower_sig"]:
                bot_acted = True
            prev_cd_sum = sum(
                float(t.get("ability_cooldown", 0.0)) for t in self._prev_st["players"][1].get("towers", [])
            )
            cur_cd_sum = sum(float(t.get("ability_cooldown", 0.0)) for t in p1.get("towers", []))
            if cur_cd_sum > prev_cd_sum + 5.0:
                bot_acted = True

            # Check if a Juggernaut was explicitly sold
            if self._prev_bot["jugg"] > b1["jugg"] and 13 <= rnd <= 15:
                self.bot_sold_jugg = True

            for a in acts:
                if a.startswith("Send"):
                    sname = a[4:]
                    self.send_counts[sname] += 1
                    if 13 <= rnd <= 15:
                        self.r13_15_send_counts[sname] += 1
                        if self.r13_first_send_round is None and sname in (
                            "GroupedRainbows",
                            "SpacedLeads",
                            "GroupedZebras",
                            "CamoRegrowRainbows",
                            "CamoLeads",
                        ):
                            self.r13_first_send_round = rnd
                            self.r13_first_send_elapsed_s = round(rel_s, 2)
                    elif 18 <= rnd <= 19:
                        self.r18_19_send_counts[sname] += 1
                    if rnd >= 22 and sname == "FastCooldownMoab":
                        self.r22p_fc_moab_count += 1
                    if sname in ("Zomg", "FastCooldownZomg") and self.first_zomg_round is None:
                        self.first_zomg_round = rnd
                        self.first_zomg_time_s = round(t_s, 2)
                        if self.record_trace:
                            self.trace_events.append(
                                f"R{rnd} t={t_s:.1f}s: SENT {sname} (cash=${b1['cash']:.0f} f40={b1['f40p']} f30={b1['f30p']} eco={b1['eco']:.0f})"
                            )
                    if sname in ("Bfb", "FastCooldownBfb") and self.first_bfb_round is None:
                        self.first_bfb_round = rnd
                        if self.record_trace:
                            self.trace_events.append(
                                f"R{rnd} t={t_s:.1f}s: SENT {sname} (cash=${b1['cash']:.0f} f40={b1['f40p']} f30={b1['f30p']} eco={b1['eco']:.0f})"
                            )
                    if sname == "FastCooldownBfb":
                        if b1["eco"] < 150.0 and b1["f40p"] == 0 and b1["f30p"] == 0:
                            self.eco_suicide_no_farm = True
                elif a == "BloonBoost":
                    if 13 <= rnd <= 15:
                        self.r13_15_bb_used += 1
                    elif 18 <= rnd <= 19:
                        self.r18_19_bb_used += 1
                elif a == "Sell":
                    if 13 <= rnd <= 15:
                        self.r13_15_sells += 1
                    if self.record_trace and rnd >= 11 and b1["f_tot"] < self._prev_bot["f_tot"]:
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

        if self.record_trace and rnd >= 11 and rnd not in self.trace_rounds:
            self.trace_rounds[rnd] = {
                "t_s": round(t_s, 1),
                "bot_cash": round(b1["cash"], 0),
                "bot_eco": round(b1["eco"], 0),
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
                "bot_gz": b1["gz"],
                "p0_eco": round(b0["eco"], 0),
                "p0_smfc": b0["smfc"],
                "p0_f20": b0["f20p"],
            }

        self._prev_st = st
        self._prev_bot = b1
        self._prev_time_s = t_s

    def classify_r13_variant(self) -> str:
        crb = self.r13_15_send_counts.get("CamoRegrowRainbows", 0) + self.p0_seen_sent_sigs_r13_15.get("CRRainbow", 0)
        cl = self.r13_15_send_counts.get("CamoLeads", 0) + self.p0_seen_sent_sigs_r13_15.get("CLead", 0)
        zeb = self.r13_15_send_counts.get("GroupedZebras", 0) + self.p0_seen_sent_sigs_r13_15.get("Zebra", 0)
        rbw = self.r13_15_send_counts.get("GroupedRainbows", 0) + self.p0_seen_sent_sigs_r13_15.get("Rainbow", 0)
        ld = self.r13_15_send_counts.get("SpacedLeads", 0) + self.p0_seen_sent_sigs_r13_15.get("Lead", 0)
        if crb > 0 or cl > 0:
            return "V2_R14_CamoRegrow"
        if zeb > 0:
            return "V1_R136_140_CounterZebra"
        if rbw > 0 or ld > 0:
            return "V0_R130_RainbowLead"
        return "None_PreR13OrNoRush"

    def finalize(self, pre_death_st: Dict[str, Any], winner_p0_code: int, term_round: int) -> Dict[str, Any]:
        self.update(pre_death_st)
        p1_end = _extract_board_counts(pre_death_st["players"][1])

        # Exact send counts combining lossless send_cooldowns diffs (cd>=5s) + p0.sent_groups_history
        # + any queued-but-unstarted blimp sends in p0.incoming_sends right at death!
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

        r18_moab_fired = (
            self.r18_19_send_counts.get("Moab", 0) > 0
            or self.p0_seen_sent_sigs_r18_19.get("Moab", 0) > 0
        )
        r18_rbw_fired = (
            self.r18_19_send_counts.get("GroupedRainbows", 0) > 0
            or self.p0_seen_sent_sigs_r18_19.get("Rainbow", 0) > 0
        )

        return {
            "p0_peak_f20": self.p0_peak_f20,
            "p0_peak_f30": self.p0_peak_f30,
            "p0_peak_f40": self.p0_peak_f40,
            "p0_peak_f42": self.p0_peak_f42,
            "p0_peak_smfc": self.p0_peak_smfc,
            "p0_peak_trip": self.p0_peak_trip,
            "p0_max_eco": round(self.p0_max_eco, 1),
            "p0_r26_peak_smfc": self.p0_r26_peak_smfc,
            "p0_r26_max_eco": round(self.p0_r26_max_eco, 1),
            "p0_r13_snap": self.p0_r13_snap,
            "peak_f20": self.peak_f20,
            "peak_f30": self.peak_f30,
            "peak_f40": self.peak_f40,
            "peak_f42": self.peak_f42,
            "peak_jugg": self.peak_jugg,
            "peak_trip": self.peak_trip,
            "peak_trip_r11_15": self.peak_trip_r11_15,
            "peak_smfc": self.peak_smfc,
            "ever_ods": self.ever_ods,
            "r11_15_ods_built": self.r11_15_ods_built,
            "ever_gz": self.ever_gz,
            "min_eco": round(self.min_eco if self.min_eco < 1e8 else 0.0, 1),
            "end_eco": round(self.end_eco, 1),
            "hit_zero_eco": self.hit_zero_eco,
            "eco_suicide_no_farm": self.eco_suicide_no_farm,
            # H6 R11-R14 telemetry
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
            # Round milestones
            "reached_r14": self.reached_r14 or term_round >= 14,
            "reached_r15": self.reached_r15 or term_round >= 15,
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
            "r20_max_zombie_00_s": round(self.r20_max_zombie_00_s, 2),
            "r25_start_farms": self.r25_start_farms,
            "r25_min_farms": None if self.r25_min_farms == 99 else self.r25_min_farms,
            "r26_start_farms": self.r26_start_farms,
            "end_farms_tot": p1_end["f_tot"],
            "end_f20p": p1_end["f20p"],
            "end_f30p": p1_end["f30p"],
            "end_f40p": p1_end["f40p"],
            "end_cash": round(p1_end["cash"], 1),
            "end_gz": p1_end["gz"],
            "end_ods": p1_end["ods"],
            "r26_ever_gz": self.r26_ever_gz,
            "r26_max_cash": round(self.r26_max_cash, 1),
            "r26_max_freeze_s": round(self.r26_max_freeze_s, 2),
            # Exact send counts
            "sent_moab": sent_moab_tot,
            "sent_moab_reg": sent_moab_reg,
            "sent_fc_moab": sent_fc_moab,
            "r22p_fc_moab": max(self.r22p_fc_moab_count, self.hist_r22p_moab_total),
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
            "first_zomg_time_s": self.first_zomg_time_s,
            # Part 3 (mode=32) fields
            "r13_variant": self.classify_r13_variant(),
            "r13_first_send_round": self.r13_first_send_round,
            "r13_first_send_elapsed_s": self.r13_first_send_elapsed_s,
            "r13_15_bb_used": self.r13_15_bb_used,
            "r13_15_sells": self.r13_15_sells,
            "r13_15_send_counts": dict(self.r13_15_send_counts),
            "r13_15_p0_sigs": dict(self.p0_seen_sent_sigs_r13_15),
            "bot_r13_start_jugg": self.bot_r13_start_jugg,
            "bot_r13_start_jugg42": self.bot_r13_start_jugg42,
            "bot_r13_start_trip": self.bot_r13_start_trip,
            "bot_r13_start_trip23": self.bot_r13_start_trip23,
            "bot_reached_floor_by_r13_15": self.bot_reached_floor_by_r13_15,
            "bot_reached_exact_42_23_floor": self.bot_reached_exact_42_23_floor,
            "bot_sold_jugg": self.bot_sold_jugg,
            "bot_floor_breached_r13_15_trip_or_smfc": self.bot_floor_breached_r13_15_trip_or_smfc,
            "bot_floor_breached_r13_15_strict_trip": self.bot_floor_breached_r13_15_strict_trip,
            "bot_min_jugg_after_floor": None if self.bot_min_jugg_after_floor == 99 else self.bot_min_jugg_after_floor,
            "bot_min_trip_plus_smfc_after_floor": (
                None if self.bot_min_trip_plus_smfc_after_floor == 99 else self.bot_min_trip_plus_smfc_after_floor
            ),
            "r18_moab_fired": r18_moab_fired,
            "r18_rbw_fired": r18_rbw_fired,
            "r18_bb_used": self.r18_19_bb_used > 0,
            "trace_rounds": self.trace_rounds if self.record_trace else None,
            "trace_events": self.trace_events[:50] if self.record_trace else None,
        }


def replay_sleep_steps_lossless(
    replayer: ExactDeathReplayer,
    snap_before: bytes,
    p0_act: Tuple[int, int, int],
    aw0: bool,
    dt_frames: int,
    tracker: GameTelemetryTracker,
) -> None:
    """For stateless DfaReferenceBot (mode=26), replays Wait4/Wait12 sleep steps at exact 0.30s resolution."""
    replayer.macro_env.restore_env_bytes(0, snap_before)
    act0_m0 = replayer._to_wait1_action(p0_act, aw0)
    noop = (0, 0, 0)
    for m in range(max(1, int(dt_frames))):
        done_m, _r, _w = replayer._step_one(replayer.macro_env, act0_m0 if m == 0 else noop, None, is_bot_env=True)
        if done_m:
            break
        cur_st = parse_snapshot_json(bytes(replayer.macro_env.snapshot_env_bytes(0)))
        tracker.update(cur_st)


def replay_final_step_safe(
    replayer: ExactDeathReplayer,
    snap_before: bytes,
    p0_act: Tuple[int, int, int],
    aw0: bool,
    dt_frames: int,
    expected_win: int,
    expected_round: int,
    bot_mode: int,
    frame_skip: int,
) -> Tuple[Dict[str, Any], int, float, int]:
    if bot_mode == 26:
        st_pre, term_tk, term_t, term_r, _ = replayer.replay_final_step(
            snap_before, p0_act, aw0, None, False, expected_win, expected_round
        )
        return st_pre, term_tk, term_t, term_r

    replayer.tick_noop_env.restore_env_bytes(0, snap_before)
    act0_m0 = replayer._to_wait1_action(p0_act, aw0)
    noop = (0, 0, 0)
    max_sub = max(frame_skip, int(dt_frames) * frame_skip)
    for sub in range(max_sub):
        cur_snap = bytes(replayer.tick_noop_env.snapshot_env_bytes(0))
        st_cur = parse_snapshot_json(cur_snap)
        done_s, rnd_s, _win_s = replayer._step_one(
            replayer.tick_noop_env,
            act0_m0 if sub == 0 else noop,
            noop,
            is_bot_env=False,
        )
        if done_s:
            return st_cur, int(st_cur["tick"]) + 1, round(float(st_cur["time_s"]) + 0.05, 3), int(rnd_s)
    st0 = parse_snapshot_json(snap_before)
    return (
        st0,
        int(st0["tick"]) + int(dt_frames) * frame_skip,
        round(float(st0["time_s"]) + int(dt_frames) * frame_skip * 0.05, 3),
        int(expected_round),
    )


@torch.no_grad()
def eval_matchup(
    model_a: Any,
    meta_a: Dict[str, Any],
    bot_mode: int,
    bot_name: str,
    map_slug: str,
    map_path: str,
    n_games: int,
    batch_size: int,
    seed: int,
    device: torch.device,
    sim2real_mask: torch.Tensor,
    trace_first_k: int = 5,
    rand_lock_until_round: int = 0,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    data_dir = "data"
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

    lock_act_t: Optional[torch.Tensor] = None
    if rand_lock_until_round > 0:
        act_idx_np, send_idx_list, _ = resolve_rand_lock_action_indices("v5", data_dir=data_dir)
        env.set_rush_lock_filter(int(rand_lock_until_round), send_idx_list, None, None)
        replayer.macro_env.set_rush_lock_filter(int(rand_lock_until_round), send_idx_list, None, None)
        lock_act_t = torch.from_numpy(act_idx_np).to(device)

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
            GameTelemetryTracker(bot_mode, record_trace=(batch_idx * eff_batch + i < trace_first_k))
            for i in range(eff_batch)
        ]
        prev_snaps: List[Optional[bytes]] = [None] * eff_batch
        prev_rounds = np.ones(eff_batch, dtype=np.int32)

        for step_idx in range(max_steps):
            if finished.all():
                break

            for i in range(take):
                if finished[i]:
                    continue
                snap_b = bytes(env.snapshot_env_bytes(i))
                prev_snaps[i] = snap_b
                s_sum = env.get_env_summary(i)
                prev_rounds[i] = int(s_sum["round"])
                if step_idx == 0 or prev_rounds[i] >= 10 or (step_idx % 2 == 0):
                    trackers[i].update(parse_snapshot_json(snap_b))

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
            if lock_act_t is not None:
                locked_rows = np.flatnonzero(prev_rounds < int(rand_lock_until_round))
                if locked_rows.size > 0:
                    lr_t = torch.from_numpy(locked_rows).to(device)
                    tm_g[lr_t[:, None], lock_act_t[None, :]] = False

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
                    if bot_mode == 26 and dt_i > 1 and (prev_rounds[i] >= 10 or int(rnd_np[i]) >= 10):
                        replay_sleep_steps_lossless(replayer, prev_snaps[i], act_tup, bool(aw_bool[i]), dt_i, trackers[i])
                    st_pre, term_tk, term_t, term_r = replay_final_step_safe(
                        replayer,
                        prev_snaps[i],
                        act_tup,
                        bool(aw_bool[i]),
                        dt_i,
                        int(win_np[i]),
                        int(rnd_np[i]),
                        bot_mode,
                        frame_skip,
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
                    if bot_mode == 26 and dt_i > 1 and prev_snaps[i] is not None and (prev_rounds[i] >= 10 or int(rnd_np[i]) >= 10):
                        replay_sleep_steps_lossless(replayer, prev_snaps[i], act_tup, bool(aw_bool[i]), dt_i, trackers[i])

            if done_mask.any():
                h[:, torch.from_numpy(done_mask).to(device), :] = 0.0

        remaining -= take
        batch_idx += 1

    elapsed_s = time.perf_counter() - t0
    agg = aggregate_matchup(
        games, meta_a["label"], bot_mode, bot_name, map_slug, seed, elapsed_s, rand_lock_until_round
    )
    return {"summary": agg, "games": games}


def eval_dfaref_mirror_offside(
    n_games: int = 40,
    batch_size: int = 20,
    seed: int = 228614,
    rand_lock_until_round: int = 0,
    trace_first_k: int = 5,
) -> Dict[str, Any]:
    """Runs DfaRef (P0 via exact expert_dfa_ref_v5_labels_into) vs DfaRef (P1 mode=26) on offside."""
    t0 = time.perf_counter()
    data_dir = "data"
    map_path = "data/maps/offside.toml"
    frame_skip = 6
    max_ticks = 20000
    place_mode = "oracle_ptr"
    ai_lens, sent_lens = parse_map_path_lengths(Path(map_path))

    eff_batch = max(1, min(int(batch_size), int(n_games)))
    env_seed = (int(seed) * 1000003 + 26 * 97 + 7) & 0xFFFFFFFFFFFFFFFF
    env = btdb_env.VecOffsideEnv(
        data_dir, eff_batch, frame_skip, max_ticks, 26, 0.0, False, [map_path], 0, True, False, env_seed
    )
    env.set_disable_reserve(True)
    env.set_wait1_only(True)

    replayer = ExactDeathReplayer(data_dir, map_path, frame_skip, max_ticks, 26, place_mode)
    lock_act_set: set[int] = set()
    if rand_lock_until_round > 0:
        act_idx_np, send_idx_list, _ = resolve_rand_lock_action_indices("v5", data_dir=data_dir)
        env.set_rush_lock_filter(int(rand_lock_until_round), send_idx_list, None, None)
        replayer.macro_env.set_rush_lock_filter(int(rand_lock_until_round), send_idx_list, None, None)
        lock_act_set = set(int(x) for x in act_idx_np.tolist())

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

    at_np = np.zeros((eff_batch,), dtype=np.int64)
    a1_np = np.zeros((eff_batch,), dtype=np.int64)
    a2_np = np.zeros((eff_batch,), dtype=np.int64)

    max_steps = (max_ticks // frame_skip) + 16
    games: List[Dict[str, Any]] = []
    remaining = int(n_games)
    batch_idx = 0

    while remaining > 0:
        take = min(eff_batch, remaining)
        env.reset_v5_into_bf16(
            obs_np, tm_np, pm_np, place_mode=place_mode, cand_bits_p0=cand_np, coarse_bits_p0=None, map_ids=mids_np
        )
        aw_np.fill(1)
        finished = np.zeros(eff_batch, dtype=bool)
        if take < eff_batch:
            finished[take:] = True

        trackers = [
            GameTelemetryTracker(26, record_trace=(batch_idx * eff_batch + i < trace_first_k))
            for i in range(eff_batch)
        ]
        prev_snaps: List[Optional[bytes]] = [None] * eff_batch
        prev_rounds = np.ones(eff_batch, dtype=np.int32)

        for step_idx in range(max_steps):
            if finished.all():
                break

            for i in range(take):
                if finished[i]:
                    continue
                snap_b = bytes(env.snapshot_env_bytes(i))
                prev_snaps[i] = snap_b
                s_sum = env.get_env_summary(i)
                prev_rounds[i] = int(s_sum["round"])
                if step_idx == 0 or prev_rounds[i] >= 10 or (step_idx % 2 == 0):
                    trackers[i].update(parse_snapshot_json(snap_b))

            env.expert_dfa_ref_v5_labels_into(0, at_np, a1_np)
            a2_np.fill(0)
            for i in range(eff_batch):
                ai = int(at_np[i])
                if ai < 0 or ai >= V5_NUM_TYPES or not tm_np[i, ai]:
                    at_np[i] = 0
                    a1_np[i] = 0
                elif lock_act_set and prev_rounds[i] < int(rand_lock_until_round) and ai in lock_act_set:
                    at_np[i] = 0
                    a1_np[i] = 0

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
                coarse_bits_p0=None,
                map_ids=mids_np,
            )

            done_mask = done_np > 0.5
            for i in range(take):
                if finished[i]:
                    continue
                if done_mask[i]:
                    assert prev_snaps[i] is not None
                    act_tup = (int(at_np[i]), int(a1_np[i]), int(a2_np[i]))
                    st_pre, term_tk, term_t, term_r = replay_final_step_safe(
                        replayer, prev_snaps[i], act_tup, True, int(dt_np[i]), int(win_np[i]), int(rnd_np[i]), 26, frame_skip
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

        remaining -= take
        batch_idx += 1

    elapsed_s = time.perf_counter() - t0
    agg = aggregate_matchup(
        games, "DfaRef_P0_OracleV5", 26, "DfaReferenceBot", "offside", seed, elapsed_s, rand_lock_until_round
    )
    return {"summary": agg, "games": games}


def aggregate_matchup(
    games: List[Dict[str, Any]],
    rl_label: str,
    bot_mode: int,
    bot_name: str,
    map_slug: str,
    seed: int,
    elapsed_s: float,
    rand_lock_until_round: int = 0,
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
    r18_tels = [t for t in tels if t["reached_r18"]]
    r20_tels = [t for t in tels if t["reached_r20"]]
    r22_tels = [t for t in tels if t["reached_r22"]]
    r25_tels = [t for t in tels if t["reached_r25"]]
    r26_tels = [t for t in tels if t["reached_r26"]]

    r26_bot_losses = [g for g in games if g["winner_p0_code"] > 0 and g["end_round"] >= 26]
    r26_bot_ai_losses = [g for g in r26_bot_losses if g["killing_threat"].get("source") == "AI"]
    r26_ai_4k_nogz = sum(
        1 for g in r26_bot_ai_losses if g["telemetry"]["end_cash"] >= 4000.0 and g["telemetry"]["end_gz"] == 0
    )
    r26_ai_never_gz = sum(1 for g in r26_bot_ai_losses if not g["telemetry"]["r26_ever_gz"])
    r26_end_zero_farms = sum(1 for t in r26_tels if t["end_farms_tot"] == 0)

    rl_losses = [g for g in games if g["winner_p0_code"] < 0]
    bot_losses = [g for g in games if g["winner_p0_code"] > 0]

    def _round_buckets(sub: List[Dict[str, Any]]) -> Dict[str, Any]:
        m = len(sub)
        return {
            "n": m,
            "lt_r13_pct": _pct(sum(1 for g in sub if g["end_round"] < 13), m),
            "r13_15_pct": _pct(sum(1 for g in sub if 13 <= g["end_round"] <= 15), m),
            "r16_17_pct": _pct(sum(1 for g in sub if 16 <= g["end_round"] <= 17), m),
            "r18_19_pct": _pct(sum(1 for g in sub if 18 <= g["end_round"] <= 19), m),
            "r20p_pct": _pct(sum(1 for g in sub if g["end_round"] >= 20), m),
        }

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
        return dict(c.most_common(8))

    r13_snaps = [t["p0_r13_snap"] for t in tels if t["p0_r13_snap"] is not None]
    rl_loss_r13_15 = [g for g in rl_losses if 13 <= g["end_round"] <= 15]

    variant_counts = dict(sorted(collections.Counter(t["r13_variant"] for t in tels).items()))
    variant_rl_wr: Dict[str, Any] = {}
    for vname in sorted(variant_counts.keys()):
        vg = [g for g in games if g["telemetry"]["r13_variant"] == vname]
        vw = sum(1 for g in vg if g["winner_p0_code"] > 0)
        vd = sum(1 for g in vg if g["winner_p0_code"] == 0)
        vl = sum(1 for g in vg if g["winner_p0_code"] < 0)
        vp, vlo, vhi = wilson_ci(vw + 0.5 * vd, len(vg))
        variant_rl_wr[vname] = {
            "n": len(vg),
            "rl_wdl": f"{vw}-{vd}-{vl}",
            "rl_wr_pct": round(vp * 100.0, 2),
            "bot_wr_pct": round((1.0 - vp) * 100.0, 2),
            "avg_r": _mean([g["end_round"] for g in vg]),
        }

    tb_r13_vals = [t["bot_tb_left_at_r13_0"] for t in tels if t["bot_tb_left_at_r13_0"] is not None]
    r14_start_f_vals = [t["bot_r14_start_farms"] for t in tels if t["bot_r14_start_farms"] is not None]
    r14_start_f20_vals = [t["bot_r14_start_f20p"] for t in tels if t["bot_r14_start_f20p"] is not None]
    r14_end_f_vals = [t["bot_r14_end_farms"] for t in tels if t["bot_r14_end_farms"] is not None]
    r14_end_f20_vals = [t["bot_r14_end_f20p"] for t in tels if t["bot_r14_end_f20p"] is not None]
    r14_min_f_vals = [t["bot_r14_min_farms"] for t in tels if t["bot_r14_min_farms"] is not None]
    r15_start_f_vals = [t["bot_r15_start_farms"] for t in tels if t["bot_r15_start_farms"] is not None]

    return {
        "rl_label": rl_label,
        "bot_mode": bot_mode,
        "bot_name": bot_name,
        "map": map_slug,
        "rand_lock_until_round": int(rand_lock_until_round),
        "seed": seed,
        "n_games": n,
        "seat": "P0_RL_vs_P1_RustBot",
        "seat_skew_pp": None,
        "seat_note": "seat_skew_pp = N/A (P0-only Rust bot API: VecOffsideEnv binds native Rust bots exclusively to P1).",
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
        "r14p_pct": _pct(len(r14_tels), n),
        "r15p_pct": _pct(len(r15_tels), n),
        "r18p_pct": _pct(len(r18_tels), n),
        "r20p_pct": _pct(len(r20_tels), n),
        "r22p_pct": _pct(len(r22_tels), n),
        "r25p_pct": _pct(len(r25_tels), n),
        "r26p_pct": _pct(len(r26_tels), n),
        "r30p_pct": _pct(sum(1 for r in rounds if r >= 30), n),
        "round_hist_rl_W": r_hist_w,
        "round_hist_rl_L": r_hist_l,
        "round_hist_D": r_hist_d,
        "buckets_all": _round_buckets(games),
        "buckets_rl_losses": _round_buckets(rl_losses),
        "buckets_bot_losses": _round_buckets(bot_losses),
        "bot_h6": {
            "peak_f20": _mean([t["peak_f20"] for t in tels]),
            "peak_f20_ge2_pct": _pct(sum(1 for t in tels if t["peak_f20"] >= 2), n),
            "ods_built_pct": _pct(sum(1 for t in tels if t["ever_ods"]), n),
            "r11_15_ods_built_pct": _pct(sum(1 for t in tels if t["r11_15_ods_built"]), n),
            "tb_left_at_r13_0_n": len(tb_r13_vals),
            "tb_left_at_r13_0_avg": _mean(tb_r13_vals),
            "tb_eq2_at_r13_0_pct": _pct(sum(1 for x in tb_r13_vals if x >= 2), len(tb_r13_vals)),
            "r13_0_f_tot_avg": _mean([t["bot_r13_0_f_tot"] for t in tels if t["bot_r13_0_f_tot"] is not None]),
            "r13_0_trips_avg": _mean([t["bot_r13_0_trips"] for t in tels if t["bot_r13_0_trips"] is not None]),
            "r14_reached_n": len(r14_start_f_vals),
            "farms_kept_r14_start_avg": _mean(r14_start_f_vals),
            "f20p_kept_r14_start_avg": _mean(r14_start_f20_vals),
            "farms_kept_r14_start_ge1_pct": _pct(sum(1 for x in r14_start_f_vals if x >= 1), len(r14_start_f_vals)),
            "farms_kept_r14_end_avg": _mean(r14_end_f_vals),
            "f20p_kept_r14_end_avg": _mean(r14_end_f20_vals),
            "farms_kept_r14_end_ge1_pct": _pct(sum(1 for x in r14_end_f_vals if x >= 1), len(r14_end_f_vals)),
            "farms_kept_r14_min_avg": _mean(r14_min_f_vals),
            "farms_kept_r14_all_games_avg": _mean([t["bot_r14_start_farms"] or 0 for t in tels]),
            "farms_kept_r15_start_avg": _mean(r15_start_f_vals),
            "farms_kept_r15_start_ge1_pct": _pct(sum(1 for x in r15_start_f_vals if x >= 1), len(r15_start_f_vals)),
            "peak_trip_r11_15": _mean([t["peak_trip_r11_15"] for t in tels]),
        },
        "bot_full": {
            "peak_f20": _mean([t["peak_f20"] for t in tels]),
            "peak_f30": _mean([t["peak_f30"] for t in tels]),
            "peak_f40": _mean([t["peak_f40"] for t in tels]),
            "peak_f42": _mean([t["peak_f42"] for t in tels]),
            "f40_ge1_pct": _pct(sum(1 for t in tels if t["peak_f40"] >= 1), n),
            "f40_ge2_pct": _pct(sum(1 for t in tels if t["peak_f40"] >= 2), n),
            "f42_ge1_pct": _pct(sum(1 for t in tels if t["peak_f42"] >= 1), n),
            "f30_ge1_pct": _pct(sum(1 for t in tels if t["peak_f30"] >= 1), n),
            "f30_ge2_pct": _pct(sum(1 for t in tels if t["peak_f30"] >= 2), n),
            "peak_jugg": _mean([t["peak_jugg"] for t in tels]),
            "peak_trip": _mean([t["peak_trip"] for t in tels]),
            "peak_smfc": _mean([t["peak_smfc"] for t in tels]),
            "ods_pct": _pct(sum(1 for t in tels if t["ever_ods"]), n),
            "gz_pct": _pct(sum(1 for t in tels if t["ever_gz"]), n),
            "min_eco": _mean([t["min_eco"] for t in tels]),
            "end_eco": _mean([t["end_eco"] for t in tels]),
            "eco_suicide_pct": _pct(sum(1 for t in tels if t["eco_suicide_no_farm"]), n),
            "hit_zero_eco_pct": _pct(sum(1 for t in tels if t["hit_zero_eco"]), n),
            "sent_moab_pct": _pct(sum(1 for t in tels if t["sent_moab"] > 0), n),
            "sent_moab_avg": _mean([t["sent_moab"] for t in tels]),
            "r22p_fc_moab_total": sum(t["r22p_fc_moab"] for t in tels),
            "sent_bfb_pct": _pct(sum(1 for t in tels if t["sent_bfb"] > 0), n),
            "sent_bfb_avg": _mean([t["sent_bfb"] for t in tels]),
            "sent_bfb_reg_avg": _mean([t["sent_bfb_reg"] for t in tels]),
            "sent_fc_bfb_avg": _mean([t["sent_fc_bfb"] for t in tels]),
            "sent_zomg_pct": _pct(sum(1 for t in tels if t["sent_zomg"] > 0), n),
            "sent_zomg_avg": _mean([t["sent_zomg"] for t in tels]),
            "sent_zomg_reg_avg": _mean([t["sent_zomg_reg"] for t in tels]),
            "sent_fc_zomg_avg": _mean([t["sent_fc_zomg"] for t in tels]),
            "first_brf_round_avg": _mean([t["first_brf_round"] for t in tels if t["first_brf_round"] is not None]),
            "first_zomg_round_avg": _mean([t["first_zomg_round"] for t in tels if t["first_zomg_round"] is not None]),
            "first_bfb_round_avg": _mean([t["first_bfb_round"] for t in tels if t["first_bfb_round"] is not None]),
        },
        "bot_r20p": {
            "n": len(r20_tels),
            "peak_f20": _mean([t["r20_peak_f20"] for t in r20_tels]),
            "f20_ge1_pct": _pct(sum(1 for t in r20_tels if t["r20_peak_f20"] >= 1), len(r20_tels)),
            "peak_f30": _mean([t["r20_peak_f30"] for t in r20_tels]),
            "f30_ge1_pct": _pct(sum(1 for t in r20_tels if t["r20_peak_f30"] >= 1), len(r20_tels)),
            "f30_ge2_pct": _pct(sum(1 for t in r20_tels if t["r20_peak_f30"] >= 2), len(r20_tels)),
            "peak_f40": _mean([t["r20_peak_f40"] for t in r20_tels]),
            "peak_f42": _mean([t["r20_peak_f42"] for t in r20_tels]),
            "f40_ge1_pct": _pct(sum(1 for t in r20_tels if t["r20_peak_f40"] >= 1), len(r20_tels)),
            "f40_ge2_pct": _pct(sum(1 for t in r20_tels if t["r20_peak_f40"] >= 2), len(r20_tels)),
            "f42_ge1_pct": _pct(sum(1 for t in r20_tels if t["r20_peak_f42"] >= 1), len(r20_tels)),
            "min_eco": _mean([t["r20_min_eco"] for t in r20_tels]),
            "end_eco": _mean([t["r20_end_eco"] for t in r20_tels]),
            "min_eco_range": [
                round(min((t["r20_min_eco"] for t in r20_tels), default=0.0), 1),
                round(max((t["r20_min_eco"] for t in r20_tels), default=0.0), 1),
            ],
            "max_zombie_00_s": round(max((t["r20_max_zombie_00_s"] for t in r20_tels), default=0.0), 2),
            "zombie_00_ge3s_cnt": sum(1 for t in r20_tels if t["r20_max_zombie_00_s"] >= 3.0),
            "r16_25_f20_ge1_pct": _pct(sum(1 for t in tels if t["r16_25_peak_f20"] >= 1), n),
            "r16_25_f20_ge2_pct": _pct(sum(1 for t in tels if t["r16_25_peak_f20"] >= 2), n),
            "sent_bfb_pct_r20p": _pct(sum(1 for t in r20_tels if t["sent_bfb"] > 0), len(r20_tels)),
            "sent_zomg_pct_r20p": _pct(sum(1 for t in r20_tels if t["sent_zomg"] > 0), len(r20_tels)),
        },
        "bot_r26p": {
            "n": len(r26_tels),
            "gz_pct_of_r26p": _pct(sum(1 for t in r26_tels if t["r26_ever_gz"]), len(r26_tels)),
            "max_freeze_s": round(max((t["r26_max_freeze_s"] for t in r26_tels), default=0.0), 2),
            "mean_max_freeze_s": _mean([t["r26_max_freeze_s"] for t in r26_tels]),
            "freeze_ge30s_cnt": sum(1 for t in r26_tels if t["r26_max_freeze_s"] >= 30.0),
            "r26_start_farms_ge1_pct": _pct(
                sum(1 for t in r26_tels if (t["r26_start_farms"] or 0) >= 1), len(r26_tels)
            ),
            "r26_start_farms_avg": _mean([t["r26_start_farms"] for t in r26_tels if t["r26_start_farms"] is not None]),
            "r26_end_zero_farms_pct": _pct(r26_end_zero_farms, len(r26_tels)),
            "r26_max_cash_med": round(statistics.median([t["r26_max_cash"] for t in r26_tels]), 0) if r26_tels else 0.0,
            "r26_ai_losses": len(r26_bot_ai_losses),
            "r26_ai_4k_nogz_cnt": r26_ai_4k_nogz,
            "r26_ai_never_gz_cnt": r26_ai_never_gz,
        },
        "r13_punisher": {
            "variants": variant_counts,
            "variant_outcomes": variant_rl_wr,
            "r13_15_bb_pct": _pct(sum(1 for t in tels if t["r13_15_bb_used"] > 0), n),
            "bot_reached_floor_pct": _pct(sum(1 for t in tels if t["bot_reached_floor_by_r13_15"]), n),
            "bot_reached_exact_42_23_pct": _pct(sum(1 for t in tels if t["bot_reached_exact_42_23_floor"]), n),
            "bot_sold_jugg_cnt": sum(1 for t in tels if t["bot_sold_jugg"]),
            "bot_floor_breached_trip_or_smfc_cnt": sum(
                1 for t in tels if t["bot_floor_breached_r13_15_trip_or_smfc"]
            ),
            "bot_floor_breached_strict_trip_cnt": sum(
                1 for t in tels if t["bot_floor_breached_r13_15_strict_trip"]
            ),
            "bot_peak_trip_r11_15_avg": _mean([t["peak_trip_r11_15"] for t in tels]),
            "bot_trip_ge3_r11_15_pct": _pct(sum(1 for t in tels if t["peak_trip_r11_15"] >= 3), n),
            "r18_reached_n": len(r18_tels),
            "r18_moab_pct_of_r18": _pct(sum(1 for t in r18_tels if t["r18_moab_fired"]), len(r18_tels)),
            "r18_bb_pct_of_r18": _pct(sum(1 for t in r18_tels if t["r18_bb_used"]), len(r18_tels)),
            "r18_rbw_pct_of_r18": _pct(sum(1 for t in r18_tels if t["r18_rbw_fired"]), len(r18_tels)),
        },
        "rl_profile": {
            "p0_peak_f20": _mean([t["p0_peak_f20"] for t in tels]),
            "p0_peak_f30": _mean([t["p0_peak_f30"] for t in tels]),
            "p0_peak_f40": _mean([t["p0_peak_f40"] for t in tels]),
            "p0_peak_f42": _mean([t["p0_peak_f42"] for t in tels]),
            "p0_peak_smfc": _mean([t["p0_peak_smfc"] for t in tels]),
            "p0_max_eco": _mean([t["p0_max_eco"] for t in tels]),
            "p0_r13_n": len(r13_snaps),
            "p0_r13_jugg_ge1_pct": _pct(sum(1 for s in r13_snaps if s["Jugg"] >= 1), len(r13_snaps)),
            "p0_r13_jugg_eq0_pct": _pct(sum(1 for s in r13_snaps if s["Jugg"] == 0), len(r13_snaps)),
            "p0_r13_zero_lead_pct": _pct(sum(1 for s in r13_snaps if s["ZERO_LEAD_POP"]), len(r13_snaps)),
            "p0_r13_zero_camo_pct": _pct(sum(1 for s in r13_snaps if s["ZERO_CAMO_DETECT"]), len(r13_snaps)),
            "p0_r13_f20_avg": _mean([s["Farms_20p"] for s in r13_snaps]),
            "rl_loss_n": len(rl_losses),
            "rl_loss_jugg_eq0_pct": _pct(sum(1 for g in rl_losses if g["loser_defense"]["Jugg"] == 0), len(rl_losses)),
            "rl_loss_zero_lead_pct": _pct(
                sum(1 for g in rl_losses if g["loser_defense"]["ZERO_LEAD_POP"]), len(rl_losses)
            ),
            "rl_loss_zero_camo_pct": _pct(
                sum(1 for g in rl_losses if g["loser_defense"]["ZERO_CAMO_DETECT"]), len(rl_losses)
            ),
            "rl_loss_unspent_tb_pct": _pct(
                sum(1 for g in rl_losses if g["loser_defense"]["TB_left"] > 0), len(rl_losses)
            ),
            "rl_loss_tb_left_avg": _mean([g["loser_defense"]["TB_left"] for g in rl_losses]),
            "rl_loss_r13_15_jugg_eq0_pct": _pct(
                sum(1 for g in rl_loss_r13_15 if g["loser_defense"]["Jugg"] == 0), len(rl_loss_r13_15)
            ),
            "rl_loss_r13_15_unspent_tb_pct": _pct(
                sum(1 for g in rl_loss_r13_15 if g["loser_defense"]["TB_left"] > 0), len(rl_loss_r13_15)
            ),
        },
        "killing_threats_on_rl_loss": _killing_sig_counts(rl_losses),
        "killing_threats_on_bot_loss": _killing_sig_counts(bot_losses),
        "sample_traces": [
            {
                "game_idx": g["game_idx"],
                "outcome_rl": g["outcome_rl"],
                "end_round": g["end_round"],
                "killing_threat": g["killing_threat"],
                "first_brf_round": g["telemetry"]["first_brf_round"],
                "first_bfb_round": g["telemetry"]["first_bfb_round"],
                "first_zomg_round": g["telemetry"]["first_zomg_round"],
                "sent_bfb": g["telemetry"]["sent_bfb"],
                "sent_zomg": g["telemetry"]["sent_zomg"],
                "r20_peak_f30": g["telemetry"]["r20_peak_f30"],
                "r20_peak_f40": g["telemetry"]["r20_peak_f40"],
                "r20_peak_f42": g["telemetry"]["r20_peak_f42"],
                "trace_rounds": g["telemetry"]["trace_rounds"],
                "trace_events": g["telemetry"]["trace_events"],
            }
            for g in games[:5]
            if g["telemetry"]["trace_rounds"] is not None
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["part1", "part2", "part3", "all"], default="all")
    ap.add_argument("--games", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=20)
    ap.add_argument("--out-dir", default="logs/offside_stage0a_verify")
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
    print(f"  offside sim_hash={offside_hash}")

    CKPTS = {
        "v3_s1_u300": "checkpoints_r12_qre_psro/seed_v5_pool/v3_s1_u300.pt",
        "r16_s1_gen": "checkpoints_r17_gen8/wave_b_league/r16_s1_gen.pt",
        "r17_s2_jugg_def": "checkpoints_r17_gen8/wave_b_league/r17_s2_jugg_def.pt",
        "r17_s4_jugg_macro": "checkpoints_r17_gen8/wave_b_league/r17_s4_jugg_macro.pt",
        "exp_r16_self": "checkpoints_r17_gen8/wave_b_league/exp_r16_self.pt",
        "r14_s2_jugg": "checkpoints_r17_gen8/wave_b_league/r14_s2_jugg.pt",
        "r15_s1_gen": "checkpoints_r17_gen8/wave_b_league/r15_s1_gen.pt",
        "r16_s4_early": "checkpoints_r16_gen7/end_league/r16_s4_early.pt",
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

    def run_and_save(
        tag: str,
        model_name: str,
        bot_mode: int,
        bot_name: str,
        map_slug: str,
        map_path: str,
        n_g: int,
        seed: int,
        rand_lock_until_round: int = 0,
    ) -> Dict[str, Any]:
        lock_sfx = f"_rlock{rand_lock_until_round}" if rand_lock_until_round > 0 else ""
        out_path = out_dir / f"{tag}_{model_name}_{map_slug}{lock_sfx}.json"
        m, meta = get_model(model_name)
        print(
            f"\n[{_utc_now()}] Running {tag}: {model_name} vs {bot_name} (mode={bot_mode}) on {map_slug}"
            f"{f' [RandLock R1-R{rand_lock_until_round - 1}]' if rand_lock_until_round > 0 else ''} ({n_g}g, seed={seed}) ...",
            flush=True,
        )
        res = eval_matchup(
            model_a=m,
            meta_a=meta,
            bot_mode=bot_mode,
            bot_name=bot_name,
            map_slug=map_slug,
            map_path=map_path,
            n_games=n_g,
            batch_size=args.batch_size,
            seed=seed,
            device=device,
            sim2real_mask=sim2real_mask,
            trace_first_k=5,
            rand_lock_until_round=rand_lock_until_round,
        )
        s = res["summary"]
        print(
            f"  DONE in {s['elapsed_s']}s | RL={s['rl_wdl']} ({s['rl_wr_pct']}% {s['rl_ci95_pct']}) | "
            f"Bot={s['bot_wdl']} ({s['bot_wr_pct']}% {s['bot_ci95_pct']}) | "
            f"AvgR={s['avg_end_round']} MaxR={s['max_end_round']} | "
            f"R15+={s['r15p_pct']}% R18+={s['r18p_pct']}% R22+={s['r22p_pct']}%",
            flush=True,
        )
        if bot_mode == 26:
            h6, bf, br20, br26 = s["bot_h6"], s["bot_full"], s["bot_r20p"], s["bot_r26p"]
            print(
                f"    H6: f20={h6['peak_f20']} ODS={h6['ods_built_pct']}% (R11-15={h6['r11_15_ods_built_pct']}%) "
                f"Farms@R14={h6['farms_kept_r14_start_avg']} (end={h6['farms_kept_r14_end_avg']}, >=1:{h6['farms_kept_r14_start_ge1_pct']}%) "
                f"TB@R13.0={h6['tb_left_at_r13_0_avg']} (==2:{h6['tb_eq2_at_r13_0_pct']}%)",
                flush=True,
            )
            print(
                f"    R20+(n={br20['n']}): f30={br20['peak_f30']} (>=2:{br20['f30_ge2_pct']}%) "
                f"f40={br20['peak_f40']} f42={br20['peak_f42']} (>=1:{br20['f40_ge1_pct']}%) | "
                f"BFB={bf['sent_bfb_pct']}% ({bf['sent_bfb_avg']}/g) ZOMG={bf['sent_zomg_pct']}% ({bf['sent_zomg_avg']}/g) | "
                f"EcoSuic={bf['eco_suicide_pct']}% ZeroEco={bf['hit_zero_eco_pct']}% | "
                f"R26+(n={br26['n']}): GZ={br26['gz_pct_of_r26p']}% NeverGZ_AI={br26['r26_ai_never_gz_cnt']}/{br26['r26_ai_losses']} "
                f"MaxFrz={br26['max_freeze_s']}s End0F={br26['r26_end_zero_farms_pct']}%",
                flush=True,
            )
        else:
            rp, rlp = s["r13_punisher"], s["rl_profile"]
            print(
                f"    R13Pun: variants={rp['variants']} | floor42/23={rp['bot_reached_exact_42_23_pct']}% "
                f"juggSold={rp['bot_sold_jugg_cnt']} trip>=3={rp['bot_trip_ge3_r11_15_pct']}% (avg={rp['bot_peak_trip_r11_15_avg']}) | "
                f"R18(n={rp['r18_reached_n']}) MOAB={rp['r18_moab_pct_of_r18']}% | "
                f"RL_Loss_J0={rlp['rl_loss_jugg_eq0_pct']}% UnspentTB={rlp['rl_loss_unspent_tb_pct']}%",
                flush=True,
            )
        out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        return s

    summaries: Dict[str, Any] = {
        "timestamp_utc": _utc_now(),
        "env": {
            "SIM_PHYSICS_VERSION": str(btdb_env.SIM_PHYSICS_VERSION),
            "V5_MASK_VERSION": str(btdb_env.V5_MASK_VERSION),
            "offside_sim_hash": offside_hash,
        },
        "results": {},
    }

    # Part 1: Offside H6 R11-R14 Hardening of DfaReferenceBot (mode=26, 40g each on offside)
    if args.part in ("part1", "all"):
        seed_off_26 = 202614 + 26000  # 228614, exact same seed as R17 Stage-0A
        for mname in [
            "v3_s1_u300",
            "r16_s1_gen",
            "r17_s2_jugg_def",
            "r17_s4_jugg_macro",
            "exp_r16_self",
            "r14_s2_jugg",
        ]:
            summaries["results"][f"part1_h6_dfaref_{mname}_offside"] = run_and_save(
                "part1_h6_dfaref", mname, 26, "DfaReferenceBot", "offside", "data/maps/offside.toml", args.games, seed_off_26
            )

    # Part 2: R20+ Farm-Outscale Closing Verification (mode=26, 40g each)
    if args.part in ("part2", "all"):
        # 2.1 battle_park unlocked (exact same seed 228917 as R17 Stage-0A!)
        seed_bp_26 = 202614 + 26000 + 3 * 101  # 228917
        for mname in ["r16_s1_gen", "r15_s1_gen"]:
            summaries["results"][f"part2_bp_dfaref_{mname}_battle_park"] = run_and_save(
                "part2_bp_dfaref",
                mname,
                26,
                "DfaReferenceBot",
                "battle_park",
                "data/maps/battle_park.toml",
                args.games,
                seed_bp_26,
            )

        # 2.2 offside under R1-R19 RandLock (until_round=20)
        seed_off_rlock = 202614 + 26000 + 20 * 101  # 230634
        for mname in ["r16_s1_gen", "r17_s2_jugg_def"]:
            summaries["results"][f"part2_off_rlock20_dfaref_{mname}_offside"] = run_and_save(
                "part2_off_rlock20_dfaref",
                mname,
                26,
                "DfaReferenceBot",
                "offside",
                "data/maps/offside.toml",
                args.games,
                seed_off_rlock,
                rand_lock_until_round=20,
            )

        # 2.2b offside DfaRef vs DfaRef mirror (unlocked, 40g)
        print(f"\n[{_utc_now()}] Running part2_off_mirror: DfaRef_P0_OracleV5 vs DfaReferenceBot (mode=26) on offside ({args.games}g) ...", flush=True)
        mirror_res = eval_dfaref_mirror_offside(
            n_games=args.games, batch_size=args.batch_size, seed=228614, rand_lock_until_round=0, trace_first_k=5
        )
        ms = mirror_res["summary"]
        print(
            f"  DONE in {ms['elapsed_s']}s | P0_DfaRef={ms['rl_wdl']} ({ms['rl_wr_pct']}%) | "
            f"P1_DfaRef={ms['bot_wdl']} ({ms['bot_wr_pct']}%) | AvgR={ms['avg_end_round']} MaxR={ms['max_end_round']} | "
            f"R20+={ms['r20p_pct']}% | P1 R20+ f30={ms['bot_r20p']['peak_f30']} (>=2:{ms['bot_r20p']['f30_ge2_pct']}%) "
            f"f42={ms['bot_r20p']['peak_f42']} (>=1:{ms['bot_r20p']['f42_ge1_pct']}%) "
            f"BFB={ms['bot_full']['sent_bfb_pct']}% ZOMG={ms['bot_full']['sent_zomg_pct']}%",
            flush=True,
        )
        (out_dir / "part2_off_mirror_dfaref_vs_dfaref_offside.json").write_text(
            json.dumps(mirror_res, indent=2), encoding="utf-8"
        )
        summaries["results"]["part2_off_mirror_dfaref_vs_dfaref_offside"] = ms

    # Part 3: Short-Map Hardened R13AllOutPunisherBot (mode=32, 40g each on offside)
    if args.part in ("part3", "all"):
        seed_off_32 = 202614 + 32000  # 234614, exact same seed as R17 Stage-0A
        for mname in ["r17_s2_jugg_def", "r16_s1_gen", "r16_s4_early", "r14_s2_jugg"]:
            summaries["results"][f"part3_r13pun_{mname}_offside"] = run_and_save(
                "part3_r13pun",
                mname,
                32,
                "R13AllOutPunisherBot",
                "offside",
                "data/maps/offside.toml",
                args.games,
                seed_off_32,
            )

    agg_path = out_dir / f"summary_{args.part}.json"
    agg_path.write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    print(f"\n[{_utc_now()}] Saved summary -> {agg_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
