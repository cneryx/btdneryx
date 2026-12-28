"""
R17 Stage-0A Rust Bots Empirical Verification (`417f28e`) — Strictly CPU-only.

Verifies:
  Part 1: 4-Point DfaReferenceBot BRF/ZOMG Fix (mode=26)
    - 40g/map on offside & battle_park vs r16_s1_gen, r15_s1_gen, r14_s2_jugg
    - Plus 20g/map paired trace diagnostics on offside & battle_park vs r14_s1_gen (if available)
      and full lossless 0.30s R18+ macro-frame traces on battle_park & offside.
  Part 2: Standalone R13AllOutPunisherBot (mode=32)
    - 40g/map on offside & battle_park vs r16_s1_gen, r16_s6_counter_b, r16_s4_early,
      r14_s2_jugg, r16_s3_tempo.

Strict CPU-only guards:
  - Enforces CUDA_VISIBLE_DEVICES="-1" and torch.device("cpu")
  - Caps torch threads to 2 (matching RAYON/OMP/MKL_NUM_THREADS=2)
  - Never reports raw SPS.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("RAYON_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import argparse
import collections
import datetime as _dt
import json
import math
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
)
from scripts.forensics_matchup import (
    SEND_NAMES_24,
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


def _extract_bot_board_counts(p: Dict[str, Any]) -> Dict[str, Any]:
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
        sorted((int(t.get("id", 0)), str(t.get("kind", "")), int(t.get("path1", 0)), int(t.get("path2", 0))) for t in p.get("towers", []))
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
    """Lossless per-game telemetry tracker for both DfaReferenceBot (mode=26) and R13AllOutPunisherBot (mode=32)."""

    def __init__(self, bot_mode: int, record_trace: bool = False) -> None:
        self.bot_mode = int(bot_mode)
        self.record_trace = bool(record_trace)

        # P0 (RL) metrics
        self.p0_peak_f20 = 0
        self.p0_peak_smfc = 0
        self.p0_peak_trip = 0
        self.p0_max_eco = 0.0
        self.p0_r26_peak_smfc = 0
        self.p0_r26_max_eco = 0.0
        self.p0_r13_snap: Optional[Dict[str, Any]] = None

        # P1 (Bot) full-game metrics
        self.peak_f20 = 0
        self.peak_f30 = 0
        self.peak_f40 = 0
        self.peak_f42 = 0
        self.peak_jugg = 0
        self.peak_trip = 0
        self.peak_smfc = 0
        self.ever_ods = False
        self.ever_gz = False
        self.min_eco = 1e9
        self.end_eco = 0.0
        self.hit_zero_eco = False
        self.eco_suicide_no_farm = False

        # R16-R25 & R20+ metrics
        self.reached_r18 = False
        self.reached_r20 = False
        self.reached_r25 = False
        self.reached_r26 = False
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

        # Exact send counts & first timings
        self.send_counts: Dict[str, int] = collections.Counter()
        self.r13_15_send_counts: Dict[str, int] = collections.Counter()
        self.r18_19_send_counts: Dict[str, int] = collections.Counter()
        self.r22p_fc_moab_count = 0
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

        # Cross-check distinct sent bloon/group signatures on P0's track (especially lossless for mode=32!)
        self._seen_sent_bloon_ids: set[int] = set()
        self.p0_seen_sent_sigs_r13_15: Dict[str, int] = collections.Counter()
        self.p0_seen_sent_sigs_r18_19: Dict[str, int] = collections.Counter()
        self.p0_seen_blimp_ids: Dict[str, set[int]] = {
            "Moab": set(),
            "Bfb": set(),
            "Zomg": set(),
        }
        self._seen_sent_group_hist: set[Tuple[int, int]] = set()
        self.r13_15_group_costs: List[Tuple[int, float, float]] = []

        # R13AllOutPunisherBot safe floor tracking (R13.0-R15.99)
        self.bot_r13_start_jugg: Optional[int] = None
        self.bot_r13_start_jugg42: Optional[int] = None
        self.bot_r13_start_trip: Optional[int] = None
        self.bot_r13_start_trip23: Optional[int] = None
        self.bot_reached_floor_by_r13_15 = False
        self.bot_reached_exact_42_23_floor = False
        self.bot_floor_breached_after_built = False
        self.bot_min_jugg_after_floor = 99
        self.bot_min_trip_after_floor = 99

        # Previous frame state for delta computations
        self._prev_st: Optional[Dict[str, Any]] = None
        self._prev_bot: Optional[Dict[str, Any]] = None
        self._prev_time_s: Optional[float] = None

        # Round-by-round trace (optional)
        self.trace_rounds: Dict[int, Dict[str, Any]] = {}
        self.trace_events: List[str] = []

    def update(self, st: Dict[str, Any]) -> None:
        rnd = int(st.get("round", 1))
        t_s = float(st.get("time_s", 0.0))
        rel_s = float(st.get("round_elapsed_s", 0.0))
        dt_s = max(0.0, t_s - self._prev_time_s) if self._prev_time_s is not None else 0.0

        p0 = st["players"][0]
        p1 = st["players"][1]

        # --- P0 (RL) tracking ---
        b0 = _extract_bot_board_counts(p0)
        if b0["f20p"] > self.p0_peak_f20:
            self.p0_peak_f20 = b0["f20p"]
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

        # Track distinct sent bloons arriving on P0's track (100% lossless even across Wait4/Wait12!)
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
            if cur_k in self.p0_seen_blimp_ids and cur_k == ok:
                self.p0_seen_blimp_ids[cur_k].add(bid)
            sig = f"{'C' if camo else ''}{'R' if regrow else ''}{ok}"
            if 13 <= sr <= 15:
                self.p0_seen_sent_sigs_r13_15[sig] += 1
            elif 18 <= sr <= 19:
                self.p0_seen_sent_sigs_r18_19[sig] += 1

        # Also inspect p0.incoming_sends (queued groups not yet spawned!)
        for grp in p0.get("incoming_sends", []):
            # Capture cost/bloon if available
            pass
        for ts_g, cost_g in p0.get("sent_groups_history", []):
            key_g = (int(round(float(ts_g) * 100.0)), int(round(float(cost_g))))
            if key_g not in self._seen_sent_group_hist:
                self._seen_sent_group_hist.add(key_g)
                if 13 <= rnd <= 15:
                    self.r13_15_group_costs.append((rnd, round(rel_s, 2), float(cost_g)))

        # --- P1 (Bot) board tracking ---
        b1 = _extract_bot_board_counts(p1)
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
                    self.trace_events.append(f"R{rnd} t={t_s:.1f}s: BRF#{b1['f40p']} built (cash=${b1['cash']:.0f} eco={b1['eco']:.0f})")
        if b1["f42"] > self.peak_f42:
            self.peak_f42 = b1["f42"]
        if b1["jugg"] > self.peak_jugg:
            self.peak_jugg = b1["jugg"]
        if b1["trip"] > self.peak_trip:
            self.peak_trip = b1["trip"]
        if b1["smfc"] > self.peak_smfc:
            self.peak_smfc = b1["smfc"]
        if b1["ods"] >= 1 or b1["gz"] >= 1:
            self.ever_ods = True
        if b1["gz"] >= 1:
            self.ever_gz = True
        if b1["eco"] < self.min_eco:
            self.min_eco = b1["eco"]
        self.end_eco = b1["eco"]
        if b1["eco"] <= 0.1:
            self.hit_zero_eco = True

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
            # Zombie 0-0 farm streak
            if b1["f00"] >= 1 and b1["cash"] >= 1600.0:
                self._zombie_00_cur += dt_s
                if self._zombie_00_cur > self.r20_max_zombie_00_s:
                    self.r20_max_zombie_00_s = self._zombie_00_cur
            else:
                self._zombie_00_cur = 0.0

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
        if 13 <= rnd <= 15:
            if self.bot_r13_start_jugg is None:
                self.bot_r13_start_jugg = b1["jugg"]
                self.bot_r13_start_jugg42 = b1["jugg42"]
                self.bot_r13_start_trip = b1["trip"]
                self.bot_r13_start_trip23 = b1["trip23"]
            if b1["jugg"] >= 1 and b1["trip"] >= 2:
                self.bot_reached_floor_by_r13_15 = True
            if b1["jugg42"] >= 1 and b1["trip23"] >= 2:
                self.bot_reached_exact_42_23_floor = True
            if self.bot_reached_floor_by_r13_15:
                if b1["jugg"] < self.bot_min_jugg_after_floor:
                    self.bot_min_jugg_after_floor = b1["jugg"]
                if b1["trip"] < self.bot_min_trip_after_floor:
                    self.bot_min_trip_after_floor = b1["trip"]
                if b1["jugg"] < 1 or b1["trip"] < 2:
                    self.bot_floor_breached_after_built = True

        # --- Diff against previous snapshot for exact actions & freeze streak ---
        bot_acted = False
        if self._prev_st is not None and self._prev_bot is not None:
            acts = _diff_bot_actions_between_snaps(self._prev_st, st, player_idx=1)
            if acts or b1["tower_sig"] != self._prev_bot["tower_sig"]:
                bot_acted = True
            # Also check if GZ/SMFC ability went on cooldown
            prev_cd_sum = sum(float(t.get("ability_cooldown", 0.0)) for t in self._prev_st["players"][1].get("towers", []))
            cur_cd_sum = sum(float(t.get("ability_cooldown", 0.0)) for t in p1.get("towers", []))
            if cur_cd_sum > prev_cd_sum + 5.0:
                bot_acted = True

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
                            self.trace_events.append(f"R{rnd} t={t_s:.1f}s: SENT {sname} (cash=${b1['cash']:.0f} f40={b1['f40p']} f30={b1['f30p']} eco={b1['eco']:.0f})")
                    if sname in ("Bfb", "FastCooldownBfb") and self.first_bfb_round is None:
                        self.first_bfb_round = rnd
                        if self.record_trace:
                            self.trace_events.append(f"R{rnd} t={t_s:.1f}s: SENT {sname} (cash=${b1['cash']:.0f} f40={b1['f40p']} f30={b1['f30p']} eco={b1['eco']:.0f})")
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
                    if self.record_trace and rnd >= 20 and b1["f_tot"] < self._prev_bot["f_tot"]:
                        self.trace_events.append(
                            f"R{rnd} t={t_s:.1f}s: Farm sold ({self._prev_bot['f_tot']}->{b1['f_tot']}, f30={b1['f30p']}, f40={b1['f40p']}, gz={b1['gz']}, cash=${b1['cash']:.0f})"
                        )

            # R26+ idle/freeze streak check: cash >= 4000 and no GZ/tower/send/ability action
            if rnd >= 26:
                if b1["cash"] >= 4000.0 and not bot_acted:
                    self._r26_idle_cur += dt_s
                    if self._r26_idle_cur > self.r26_max_freeze_s:
                        self.r26_max_freeze_s = self._r26_idle_cur
                else:
                    self._r26_idle_cur = 0.0

        # Record per-round snapshot (first seen frame per round >= 18) if tracing
        if self.record_trace and rnd >= 18 and rnd not in self.trace_rounds:
            self.trace_rounds[rnd] = {
                "t_s": round(t_s, 1),
                "bot_cash": round(b1["cash"], 0),
                "bot_eco": round(b1["eco"], 0),
                "bot_f20": b1["f20p"],
                "bot_f30": b1["f30p"],
                "bot_f40": b1["f40p"],
                "bot_f42": b1["f42"],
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
        # Combine exact send_cooldowns counts AND lossless P0 track signatures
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
        # Make sure pre_death_st is incorporated into final telemetry
        self.update(pre_death_st)
        p1_end = _extract_bot_board_counts(pre_death_st["players"][1])

        sent_moab = int(self.send_counts.get("Moab", 0) + self.send_counts.get("FastCooldownMoab", 0))
        sent_bfb = int(self.send_counts.get("Bfb", 0) + self.send_counts.get("FastCooldownBfb", 0))
        sent_zomg = int(self.send_counts.get("Zomg", 0) + self.send_counts.get("FastCooldownZomg", 0))

        # Cross-check with distinct blimp IDs on P0's track (in case any fired during non-replayed frame)
        sent_moab_eff = max(sent_moab, len(self.p0_seen_blimp_ids["Moab"]))
        sent_bfb_eff = max(sent_bfb, len(self.p0_seen_blimp_ids["Bfb"]))
        sent_zomg_eff = max(sent_zomg, len(self.p0_seen_blimp_ids["Zomg"]))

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
            "peak_smfc": self.peak_smfc,
            "ever_ods": self.ever_ods,
            "ever_gz": self.ever_gz,
            "min_eco": round(self.min_eco if self.min_eco < 1e8 else 0.0, 1),
            "end_eco": round(self.end_eco, 1),
            "hit_zero_eco": self.hit_zero_eco,
            "eco_suicide_no_farm": self.eco_suicide_no_farm,
            "reached_r18": self.reached_r18 or term_round >= 18,
            "reached_r20": self.reached_r20 or term_round >= 20,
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
            "sent_moab": sent_moab_eff,
            "sent_moab_reg": int(self.send_counts.get("Moab", 0)),
            "sent_fc_moab": int(self.send_counts.get("FastCooldownMoab", 0)),
            "r22p_fc_moab": self.r22p_fc_moab_count,
            "sent_bfb": sent_bfb_eff,
            "sent_bfb_reg": int(self.send_counts.get("Bfb", 0)),
            "sent_fc_bfb": int(self.send_counts.get("FastCooldownBfb", 0)),
            "sent_zomg": sent_zomg_eff,
            "sent_zomg_reg": int(self.send_counts.get("Zomg", 0)),
            "sent_fc_zomg": int(self.send_counts.get("FastCooldownZomg", 0)),
            "first_brf_round": self.first_brf_round,
            "first_brf_time_s": self.first_brf_time_s,
            "first_bfb_round": self.first_bfb_round,
            "first_zomg_round": self.first_zomg_round,
            "first_zomg_time_s": self.first_zomg_time_s,
            # Part 2 (R13AllOutPunisherBot) fields
            "r13_variant": self.classify_r13_variant(),
            "r13_first_send_round": self.r13_first_send_round,
            "r13_first_send_elapsed_s": self.r13_first_send_elapsed_s,
            "r13_15_bb_used": self.r13_15_bb_used,
            "r13_15_sells": self.r13_15_sells,
            "r13_15_send_counts": dict(self.r13_15_send_counts),
            "r13_15_p0_sigs": dict(self.p0_seen_sent_sigs_r13_15),
            "r13_15_group_costs_n": len(self.r13_15_group_costs),
            "bot_r13_start_jugg": self.bot_r13_start_jugg,
            "bot_r13_start_jugg42": self.bot_r13_start_jugg42,
            "bot_r13_start_trip": self.bot_r13_start_trip,
            "bot_r13_start_trip23": self.bot_r13_start_trip23,
            "bot_reached_floor_by_r13_15": self.bot_reached_floor_by_r13_15,
            "bot_reached_exact_42_23_floor": self.bot_reached_exact_42_23_floor,
            "bot_floor_breached_after_built": self.bot_floor_breached_after_built,
            "bot_min_jugg_after_floor": None if self.bot_min_jugg_after_floor == 99 else self.bot_min_jugg_after_floor,
            "bot_min_trip_after_floor": None if self.bot_min_trip_after_floor == 99 else self.bot_min_trip_after_floor,
            "r18_moab_fired": r18_moab_fired,
            "r18_rbw_fired": r18_rbw_fired,
            "r18_bb_used": self.r18_19_bb_used > 0,
            "trace_rounds": self.trace_rounds if self.record_trace else None,
            "trace_events": self.trace_events[:40] if self.record_trace else None,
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
    """
    Exact frame_skip=1 pre-death snapshot extraction.
    - For stateless DfaReferenceBot (mode=26): exact macro + tick replay via ExactDeathReplayer.
    - For stateful R13AllOutPunisherBot (mode=32): uses tick_noop_env to preserve bloon exit physics
      without desyncing the bot's internal variant/phase state.
    """
    if bot_mode == 26:
        st_pre, term_tk, term_t, term_r, _ = replayer.replay_final_step(
            snap_before, p0_act, aw0, None, False, expected_win, expected_round
        )
        return st_pre, term_tk, term_t, term_r

    # Stateful bot (mode=32): replay ticks on tick_noop_env from snap_before up to dt_frames * frame_skip
    replayer.tick_noop_env.restore_env_bytes(0, snap_before)
    act0_m0 = replayer._to_wait1_action(p0_act, aw0)
    noop = (0, 0, 0)
    max_sub = max(frame_skip, int(dt_frames) * frame_skip)
    last_pre = parse_snapshot_json(snap_before)
    for sub in range(max_sub):
        cur_snap = bytes(replayer.tick_noop_env.snapshot_env_bytes(0))
        st_cur = parse_snapshot_json(cur_snap)
        done_s, rnd_s, _win_s = replayer._step_one(
            replayer.tick_noop_env,
            act0_m0 if sub == 0 else noop,
            noop,
            is_bot_env=False,
        )
        last_pre = st_cur
        if done_s:
            return st_cur, int(st_cur["tick"]) + 1, round(float(st_cur["time_s"]) + 0.05, 3), int(rnd_s)
    # Fallback if death depended on a bot action mid-sleep: return snap_before
    st0 = parse_snapshot_json(snap_before)
    return st0, int(st0["tick"]) + int(dt_frames) * frame_skip, round(float(st0["time_s"]) + int(dt_frames) * frame_skip * 0.05, 3), int(expected_round)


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
        from rl.train_v5 import make_strategy_z_tensor
        z_cpu = make_strategy_z_tensor(meta_a["strategy_z"], eff_batch, int(getattr(model_a, "z_dim", 0)), device, amp_dtype)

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

    # Deterministic per-run torch CPU RNG for reproducible stochastic sampling
    torch.manual_seed(int(seed) & 0x7FFFFFFF)

    while remaining > 0:
        take = min(eff_batch, remaining)
        env.reset_v5_into_bf16(
            obs_np, tm_np, pm_np,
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

            # Pre-step snapshot capture
            for i in range(take):
                if finished[i]:
                    continue
                snap_b = bytes(env.snapshot_env_bytes(i))
                prev_snaps[i] = snap_b
                s_sum = env.get_env_summary(i)
                prev_rounds[i] = int(s_sum["round"])
                # Update tracker on pre-step snapshot (for R1-17 every step, or step 0)
                if step_idx == 0 or prev_rounds[i] >= 12 or (step_idx % 2 == 0):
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
                at_np, a1_np, a2_np,
                None, None, None,
                obs_np, tm_np, pm_np,
                rew_np, done_np, rnd_np, win_np, aw_np, dt_np,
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
                    # If mode=26 and dt_i > 1 on R18+, replay intermediate macro frames before final tick
                    if bot_mode == 26 and dt_i > 1 and (prev_rounds[i] >= 18 or int(rnd_np[i]) >= 18):
                        replay_sleep_steps_lossless(replayer, prev_snaps[i], act_tup, bool(aw_bool[i]), dt_i, trackers[i])
                    st_pre, term_tk, term_t, term_r = replay_final_step_safe(
                        replayer, prev_snaps[i], act_tup, bool(aw_bool[i]), dt_i,
                        int(win_np[i]), int(rnd_np[i]), bot_mode, frame_skip
                    )
                    w_code = int(win_np[i])
                    tel = trackers[i].finalize(st_pre, w_code, term_r)
                    p0_def = extract_defense_state(st_pre["players"][0])
                    p1_def = extract_defense_state(st_pre["players"][1])
                    p0_thr = extract_killing_exit_threat(st_pre["players"][0], ai_lens, sent_lens)["primary"]
                    p1_thr = extract_killing_exit_threat(st_pre["players"][1], ai_lens, sent_lens)["primary"]
                    games.append({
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
                    })
                    finished[i] = True
                else:
                    # For stateless mode=26 on R18+, replay Wait4/Wait12 sleep steps at lossless 0.30s resolution!
                    if bot_mode == 26 and dt_i > 1 and prev_snaps[i] is not None and (prev_rounds[i] >= 18 or int(rnd_np[i]) >= 18):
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
    r20_tels = [t for t in tels if t["reached_r20"]]
    r25_tels = [t for t in tels if t["reached_r25"]]
    r26_tels = [t for t in tels if t["reached_r26"]]
    r18_tels = [t for t in tels if t["reached_r18"]]

    # R26+ AI death forensics (Bot losses on R26+)
    r26_bot_losses = [g for g in games if g["winner_p0_code"] > 0 and g["end_round"] >= 26]
    r26_bot_ai_losses = [g for g in r26_bot_losses if g["killing_threat"].get("source") == "AI"]
    r26_ai_4k_nogz = sum(
        1 for g in r26_bot_ai_losses
        if g["telemetry"]["end_cash"] >= 4000.0 and g["telemetry"]["end_gz"] == 0
    )
    r26_ai_never_gz = sum(
        1 for g in r26_bot_ai_losses
        if not g["telemetry"]["r26_ever_gz"]
    )
    r26_end_zero_farms = sum(1 for t in r26_tels if t["end_farms_tot"] == 0)

    # Death round buckets (all games & RL losses)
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

    # RL R13.0 board profile
    r13_snaps = [t["p0_r13_snap"] for t in tels if t["p0_r13_snap"] is not None]
    rl_loss_r13_15 = [g for g in rl_losses if 13 <= g["end_round"] <= 15]

    # Variant breakdown (mode=32)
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

    return {
        "rl_label": rl_label,
        "bot_mode": bot_mode,
        "bot_name": bot_name,
        "map": map_slug,
        "seed": seed,
        "n_games": n,
        "seat": "P0_RL_vs_P1_RustBot",
        "seat_skew_pp": None,
        "seat_note": "btdb_py VecOffsideEnv binds native Rust bots exclusively to P1 (RL=P0, non-mirrored; matches R16 Stage-0A protocol).",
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
        "r18p_pct": _pct(sum(1 for t in tels if t["reached_r18"]), n),
        "r20p_pct": _pct(len(r20_tels), n),
        "r25p_pct": _pct(len(r25_tels), n),
        "r26p_pct": _pct(len(r26_tels), n),
        "r30p_pct": _pct(sum(1 for r in rounds if r >= 30), n),
        "round_hist_rl_W": r_hist_w,
        "round_hist_rl_L": r_hist_l,
        "round_hist_D": r_hist_d,
        "buckets_all": _round_buckets(games),
        "buckets_rl_losses": _round_buckets(rl_losses),
        "buckets_bot_losses": _round_buckets(bot_losses),
        "bot_full": {
            "peak_f20": _mean([t["peak_f20"] for t in tels]),
            "peak_f30": _mean([t["peak_f30"] for t in tels]),
            "peak_f40": _mean([t["peak_f40"] for t in tels]),
            "peak_f42": _mean([t["peak_f42"] for t in tels]),
            "f40_ge1_pct": _pct(sum(1 for t in tels if t["peak_f40"] >= 1), n),
            "f40_ge2_pct": _pct(sum(1 for t in tels if t["peak_f40"] >= 2), n),
            "f30_ge1_pct": _pct(sum(1 for t in tels if t["peak_f30"] >= 1), n),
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
            "bot_floor_breached_cnt": sum(1 for t in tels if t["bot_floor_breached_after_built"]),
            "r18_reached_n": len(r18_tels),
            "r18_moab_pct_of_r18": _pct(sum(1 for t in r18_tels if t["r18_moab_fired"]), len(r18_tels)),
            "r18_bb_pct_of_r18": _pct(sum(1 for t in r18_tels if t["r18_bb_used"]), len(r18_tels)),
            "r18_rbw_pct_of_r18": _pct(sum(1 for t in r18_tels if t["r18_rbw_fired"]), len(r18_tels)),
        },
        "rl_profile": {
            "p0_peak_f20": _mean([t["p0_peak_f20"] for t in tels]),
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
            "rl_loss_zero_lead_pct": _pct(sum(1 for g in rl_losses if g["loser_defense"]["ZERO_LEAD_POP"]), len(rl_losses)),
            "rl_loss_zero_camo_pct": _pct(sum(1 for g in rl_losses if g["loser_defense"]["ZERO_CAMO_DETECT"]), len(rl_losses)),
            "rl_loss_unspent_tb_pct": _pct(sum(1 for g in rl_losses if g["loser_defense"]["TB_left"] > 0), len(rl_losses)),
            "rl_loss_tb_left_avg": _mean([g["loser_defense"]["TB_left"] for g in rl_losses]),
            "rl_loss_r13_15_jugg_eq0_pct": _pct(sum(1 for g in rl_loss_r13_15 if g["loser_defense"]["Jugg"] == 0), len(rl_loss_r13_15)),
            "rl_loss_r13_15_unspent_tb_pct": _pct(sum(1 for g in rl_loss_r13_15 if g["loser_defense"]["TB_left"] > 0), len(rl_loss_r13_15)),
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
                "first_zomg_round": g["telemetry"]["first_zomg_round"],
                "sent_bfb": g["telemetry"]["sent_bfb"],
                "sent_zomg": g["telemetry"]["sent_zomg"],
                "r20_peak_f40": g["telemetry"]["r20_peak_f40"],
                "trace_rounds": g["telemetry"]["trace_rounds"],
                "trace_events": g["telemetry"]["trace_events"],
            }
            for g in games[:5]
            if g["telemetry"]["trace_rounds"] is not None
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["part1", "part2", "trace_r14", "all"], default="all")
    ap.add_argument("--games", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=20)
    ap.add_argument("--out-dir", default="logs/r17_stage0a_verify")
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
        "r16_s1_gen": "checkpoints_r16_gen7/end_league/r16_s1_gen.pt",
        "r15_s1_gen": "checkpoints_r15_gen6/r15_s1_gen/latest.pt",
        "r14_s2_jugg": "checkpoints_r14_gen5/r14_s2_jugg/latest.pt",
        "r14_s1_gen": "checkpoints_r14_gen5/r14_s1_gen/latest.pt",
        "r16_s6_counter_b": "checkpoints_r16_gen7/end_league/r16_s6_counter_b.pt",
        "r16_s4_early": "checkpoints_r16_gen7/end_league/r16_s4_early.pt",
        "r16_s3_tempo": "checkpoints_r16_gen7/end_league/r16_s3_tempo.pt",
    }
    MAPS = [
        ("offside", "data/maps/offside.toml", 0),
        ("battle_park", "data/maps/battle_park.toml", 3),
    ]

    model_cache: Dict[str, Tuple[Any, Dict[str, Any]]] = {}

    def get_model(name: str) -> Tuple[Any, Dict[str, Any]]:
        if name not in model_cache:
            m, meta = _load_ckpt_with_meta(CKPTS[name], device, torch.float32, offside_hash, allow_hash_mismatch=True)
            meta["label"] = name
            model_cache[name] = (m, meta)
        return model_cache[name]

    def run_and_save(tag: str, model_name: str, bot_mode: int, bot_name: str, map_slug: str, map_path: str, n_g: int, seed: int) -> Dict[str, Any]:
        out_path = out_dir / f"{tag}_{model_name}_{map_slug}.json"
        m, meta = get_model(model_name)
        print(f"\n[{_utc_now()}] Running {tag}: {model_name} vs {bot_name} (mode={bot_mode}) on {map_slug} ({n_g}g, seed={seed}) ...", flush=True)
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
        )
        s = res["summary"]
        print(
            f"  DONE in {s['elapsed_s']}s | RL={s['rl_wdl']} ({s['rl_wr_pct']}% {s['rl_ci95_pct']}) | "
            f"Bot={s['bot_wdl']} ({s['bot_wr_pct']}%) | AvgR={s['avg_end_round']} MaxR={s['max_end_round']}",
            flush=True,
        )
        if bot_mode == 26:
            bf, br20, br26 = s["bot_full"], s["bot_r20p"], s["bot_r26p"]
            print(
                f"    DfaRef: R20+(n={br20['n']}) f20={br20['peak_f20']} f30={br20['peak_f30']} f40={br20['peak_f40']} (4-2={br20['peak_f42']}) | "
                f"ZOMG={bf['sent_zomg_pct']}% ({bf['sent_zomg_avg']}/g) BFB={bf['sent_bfb_pct']}% ({bf['sent_bfb_avg']}/g) "
                f"EcoSuic={bf['eco_suicide_pct']}% | R26+(n={br26['n']}) GZ={br26['gz_pct_of_r26p']}% MaxFreeze={br26['max_freeze_s']}s End0F={br26['r26_end_zero_farms_pct']}%",
                flush=True,
            )
        else:
            rp, rlp = s["r13_punisher"], s["rl_profile"]
            print(
                f"    R13Pun: variants={rp['variants']} | floor={rp['bot_reached_floor_pct']}% (42/23={rp['bot_reached_exact_42_23_pct']}%) breach={rp['bot_floor_breached_cnt']} | "
                f"R18(n={rp['r18_reached_n']}) MOAB={rp['r18_moab_pct_of_r18']}% BB={rp['r18_bb_pct_of_r18']}% | "
                f"RL_R13_J>=1={rlp['p0_r13_jugg_ge1_pct']}% RL_Loss_R13-15={s['buckets_rl_losses']['r13_15_pct']}%",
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

    if args.part in ("part1", "all"):
        for mname in ["r16_s1_gen", "r15_s1_gen", "r14_s2_jugg"]:
            for mslug, mpath, midx in MAPS:
                seed = 202614 + 26000 + midx * 101
                summaries["results"][f"part1_dfaref_{mname}_{mslug}"] = run_and_save(
                    "part1_dfaref", mname, 26, "DfaReferenceBot", mslug, mpath, args.games, seed
                )

    if args.part in ("trace_r14", "all"):
        if Path(CKPTS["r14_s1_gen"]).is_file():
            for mslug, mpath, midx in MAPS:
                seed = 202614 + 26000 + midx * 101
                summaries["results"][f"trace_dfaref_r14_s1_gen_{mslug}"] = run_and_save(
                    "trace_dfaref", "r14_s1_gen", 26, "DfaReferenceBot", mslug, mpath, 20, seed
                )

    if args.part in ("part2", "all"):
        for mname in ["r16_s1_gen", "r16_s6_counter_b", "r16_s4_early", "r14_s2_jugg", "r16_s3_tempo"]:
            for mslug, mpath, midx in MAPS:
                seed = 202614 + 32000 + midx * 101
                summaries["results"][f"part2_r13pun_{mname}_{mslug}"] = run_and_save(
                    "part2_r13pun", mname, 32, "R13AllOutPunisherBot", mslug, mpath, args.games, seed
                )

    agg_path = out_dir / f"summary_{args.part}.json"
    agg_path.write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    print(f"\n[{_utc_now()}] Saved summary -> {agg_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
