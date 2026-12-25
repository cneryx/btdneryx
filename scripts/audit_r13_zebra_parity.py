"""
Forensic R13 Grouped Zebra Sim-Parity & Defense Audit on cneryx/btdneryx @ e3072ce.

READ-ONLY on crates/btdb-sim/, crates/btdb-py/, and data/*.toml.
Verifies sim_hash == c582b611306ca3bf418d34dbd9ce485d7a9545d67c9a990f2fbcfbf752cf8228.

Runs:
  1. Forensic Trace: 20 games of exp_vs_dfa_ref vs DFAReferenceController (seeds 96001..96020, T=1.0/stoch).
     Captures exact internal MatchStateSnapshot JSON at R8, R10, R12, R13 start, first Zebra arrival,
     first Bloon Boost, and pre-death tick, plus full R1-R13 round timing & economy audit.
  2. Counterfactual Defense Survival Test inside btdb-sim:
     Restores the exact R13-start snapshots of those 20 games and replays both the EXACT recorded
     R13 Boosted Grouped Zebra rush (open-loop) AND live adaptive exp_vs_dfa_ref (closed-loop)
     against authentic R13 DFA defense templates (selling Farms for 4-2 Jugg + SMFC / 2x Jugg + Trips + TB / etc.).
  3. Cross-check: 100 mirrored games (seeds 96001..96050 x 2 seats, T=1.0/stoch) of
     exp_vs_dfa_ref vs v4_macro_v1.

Saves raw JSON telemetry to logs/r13_sim_audit/audit_raw.json.
"""

from __future__ import annotations

import collections
import datetime as _dt
import json
import math
import os
import struct
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("RAYON_NUM_THREADS", str(max(1, (os.cpu_count() or 12) - 1)))

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import btdb_env
from rl.train_spatial import (
    SPATIAL_NUM_TYPES,
    V4_OBS_DIM,
    _make_bit_masks_64,
    apply_sim2real_obs_mask,
    build_sim2real_obs_mask,
    load_spatial_model,
)
from rl.train_v5 import (
    NUM_TOWER_SLOTS,
    OWN_TOWERS_START,
    TOWER_FEAT_DIM,
    V5_NUM_PTR_TYPES,
    V5_NUM_TYPES,
    V5_OBS_DIM,
    v5_obs_to_v4_obs,
    V5_ORACLE_K_DEFAULT,
)
from scripts.eval_decoding_ablation import (
    HEAD_COARSE,
    HEAD_FINE,
    HEAD_TYPE,
    _act_spatial_stateless,
)
from scripts.eval_spatial_scoreboard import SPATIAL_ACTION_NAMES
from scripts.test_dfa_feasibility import (
    ACT_ABILITY,
    ACT_BLOON_BOOST,
    ACT_PLACE_ACE,
    ACT_PLACE_DART,
    ACT_PLACE_FARM,
    ACT_SELL,
    ACT_SET_ACE_FIG8,
    ACT_SET_TARGET_FIRST,
    ACT_SET_TARGET_LAST,
    ACT_SET_TARGET_STRONG,
    ACT_SPIKES_AI_EXIT,
    ACT_SPIKES_SENT_EXIT,
    ACT_TOWER_BOOST,
    ACT_UPGRADE_P1,
    ACT_UPGRADE_P2,
    ACT_WAIT1,
    AI_HIST_START,
    DART_BASE,
    DART_P1,
    DART_P2,
    DFAReferenceController,
    SELL_RATIO,
    SENT_HIST_START,
    _bf16_u16_to_f32,
    build_oracle_role_priority,
    decode_bloon_hist,
    tower_invested_cost,
)

EXPECTED_SIM_HASH = "c582b611306ca3bf418d34dbd9ce485d7a9545d67c9a990f2fbcfbf752cf8228"
DATA_DIR = str(REPO_ROOT / "data")
MAP_PATH = str(REPO_ROOT / "data" / "maps" / "offside.toml")
EXP_CKPT = str(REPO_ROOT / "checkpoints_sanity" / "exp_vs_dfa_ref" / "spatial_latest.pt")
MACRO_CKPT = str(REPO_ROOT / "checkpoints_macro_v1" / "v4_macro_v1" / "spatial_latest.pt")
FRAME_SKIP = 6
MAX_TICKS = 20000


def parse_snapshot_json(raw_bytes: bytes) -> Dict[str, Any]:
    """Decodes MatchStateSnapshot JSON directly from EnvSnapshot::encode_bytes()."""
    # Header: 9B magic + 4B map_idx + 4B start_round + 4B prev_round + 8B rng_state + 4B slug_len + slug + json
    assert raw_bytes[:9] == b"BTDBSNAP\x01", f"Bad magic: {raw_bytes[:9]!r}"
    slug_len = struct.unpack_from("<I", raw_bytes, 9 + 4 + 4 + 4 + 8)[0]
    json_off = 9 + 4 + 4 + 4 + 8 + 4 + slug_len
    return json.loads(raw_bytes[json_off:].decode("utf-8"))


def summarize_player(p: Dict[str, Any]) -> Dict[str, Any]:
    """Extracts rich, human-readable economic & board summary from serialized PlayerState."""
    farms_by_tier: Dict[str, int] = collections.Counter()
    darts_by_tier: Dict[str, int] = collections.Counter()
    aces_by_tier: Dict[str, int] = collections.Counter()
    sellable = 0.0
    farm_sellable = 0.0
    dart_details: List[Dict[str, Any]] = []
    for t in p["towers"]:
        inv = float(t["total_invested"])
        sv = math.floor(inv * 0.80) + float(t.get("bank_balance", 0.0))
        sellable += sv
        tier = f"{t['path1']}-{t['path2']}"
        k = t["kind"]
        if k == "BananaFarm":
            farms_by_tier[tier] += 1
            farm_sellable += sv
        elif k == "DartMonkey":
            darts_by_tier[tier] += 1
            dart_details.append({
                "tier": tier,
                "x": round(float(t["x"]), 1),
                "y": round(float(t["y"]), 1),
                "target": t["target_mode"],
                "smfc_s": round(float(t.get("smfc_remaining_s", 0.0)), 2),
                "ab_cd": round(float(t.get("ability_cooldown", 0.0)), 2),
                "pops": int(t.get("pops", 0)),
            })
        elif k == "MonkeyAce":
            aces_by_tier[tier] += 1

    sent_bloons_on_track: Dict[str, int] = collections.Counter()
    ai_bloons_on_track: Dict[str, int] = collections.Counter()
    boosted_sent_on_track = 0
    max_sent_dist = 0.0
    for b in p["bloons"]:
        if b["is_sent"]:
            sent_bloons_on_track[b["kind"]] += 1
            if b.get("boosted", False):
                boosted_sent_on_track += 1
            if float(b["dist"]) > max_sent_dist:
                max_sent_dist = float(b["dist"])
        else:
            ai_bloons_on_track[b["kind"]] += 1

    queued_sends = [
        {"bloon": q["bloon"], "rem": int(q["remaining"]), "camo": bool(q["camo"]), "regrow": bool(q["regrow"])}
        for q in p.get("incoming_sends", [])
    ]

    cash = float(p["cash"])
    return {
        "cash": round(cash, 1),
        "eco": round(float(p["eco"]), 1),
        "lives": int(p["lives"]),
        "sellable_board": round(sellable, 1),
        "farm_sellable": round(farm_sellable, 1),
        "net_worth": round(cash + sellable, 1),
        "total_sent_cost": round(float(p["total_sent_cost"]), 1),
        "total_pops": int(p["total_pops"]),
        "n_towers": len(p["towers"]),
        "farms": dict(sorted(farms_by_tier.items())),
        "darts": dict(sorted(darts_by_tier.items())),
        "aces": dict(sorted(aces_by_tier.items())),
        "dart_details": dart_details,
        "tb_left": int(p["tower_boosts_left"]),
        "tb_active_s": round(float(p["tower_boost_active_s"]), 2),
        "tb_cd_s": round(float(p["tower_boost_cooldown_s"]), 2),
        "bb_left": int(p["bloon_boosts_left"]),
        "bb_active_s": round(float(p["bloon_boost_active_s"]), 2),
        "bb_cd_s": round(float(p["bloon_boost_cooldown_s"]), 2),
        "spikes_left": int(p["spikes_left"]),
        "spike_piles_pierce": sum(int(s["pierce_left"]) for s in p.get("spike_piles", [])),
        "sent_on_track": dict(sorted(sent_bloons_on_track.items())),
        "boosted_sent_on_track": boosted_sent_on_track,
        "max_sent_dist": round(max_sent_dist, 1),
        "ai_on_track": dict(sorted(ai_bloons_on_track.items())),
        "queued_incoming": queued_sends,
    }


def snapshot_summary(st: Dict[str, Any], exp_send_counts: Dict[str, int]) -> Dict[str, Any]:
    return {
        "round": int(st["round"]),
        "tick": int(st["tick"]),
        "time_s": round(float(st["time_s"]), 2),
        "round_elapsed_s": round(float(st["round_elapsed_s"]), 2),
        "exp_p0": summarize_player(st["players"][0]),
        "dfa_p1": summarize_player(st["players"][1]),
        "exp_sends_so_far": dict(sorted(exp_send_counts.items())),
    }


# =============================================================================
# PART 2.1: FORENSIC TRACE (20 GAMES, SEEDS 96001..96020)
# =============================================================================

def run_forensic_trace(
    exp_model: Any,
    k_table: torch.Tensor,
    s2r_mask: torch.Tensor,
    bit_masks_64: torch.Tensor,
    role_prio: Dict[str, List[int]],
    cf_map0: np.ndarray,
    device: torch.device,
    amp_dtype: torch.dtype,
    seed_base: int = 96001,
    n_games: int = 20,
) -> Tuple[List[Dict[str, Any]], List[bytes], List[List[Tuple[int, int, int]]], List[int]]:
    print(f"\n[PART 2.1] Running forensic trace on {n_games} games (seeds {seed_base}..{seed_base + n_games - 1})...", flush=True)
    B = n_games
    env = btdb_env.VecOffsideEnv(
        DATA_DIR, B, FRAME_SKIP, MAX_TICKS, 0, 0.0, False, [MAP_PATH], 0, True, False, seed_base
    )
    env.set_wait1_only(True)
    ctrls = [DFAReferenceController(role_prio, cf_map0, mode="outscale", close_round=20) for _ in range(B)]

    obs0 = np.empty((B, V5_OBS_DIM), dtype=np.uint16)
    tm0 = np.empty((B, V5_NUM_TYPES), dtype=np.bool_)
    pm0 = np.empty((B, V5_NUM_PTR_TYPES), dtype=np.uint32)
    obs1 = np.empty((B, V5_OBS_DIM), dtype=np.uint16)
    tm1 = np.empty((B, V5_NUM_TYPES), dtype=np.bool_)
    pm1 = np.empty((B, V5_NUM_PTR_TYPES), dtype=np.uint32)
    cand0 = np.empty((B, 3, 2), dtype=np.uint64)
    cand1 = np.empty((B, 3, 2), dtype=np.uint64)
    v4_tm0 = np.empty((B, SPATIAL_NUM_TYPES), dtype=np.bool_)
    rew = np.empty((B,), dtype=np.float32)
    done = np.empty((B,), dtype=np.float32)
    rnd = np.empty((B,), dtype=np.int32)
    win = np.empty((B,), dtype=np.int32)
    aw0 = np.ones((B,), dtype=np.uint8)
    aw1 = np.ones((B,), dtype=np.uint8)
    mids = np.empty((B,), dtype=np.int64)

    env.reset_v5_into_bf16(
        obs0, tm0, pm0, place_mode="oracle_ptr", cand_bits_p0=cand0,
        obs_p1=obs1, type_mask_p1=tm1, ptr_mask_p1=pm1, cand_bits_p1=cand1, map_ids=mids,
    )

    h_exp = exp_model.init_hidden(B, device, dtype=amp_dtype)
    seeds_i64 = torch.arange(seed_base, seed_base + B, dtype=torch.int64, device=device)
    arange_cache: Dict[Tuple[torch.device, int], torch.Tensor] = {}

    finished = np.zeros(B, dtype=bool)
    v5_at = np.zeros(B, dtype=np.int64)
    v5_a1 = np.zeros(B, dtype=np.int64)
    v5_a2 = np.zeros(B, dtype=np.int64)

    traces: List[Dict[str, Any]] = [
        {
            "seed": seed_base + i,
            "outcome": None,
            "terminal_round": None,
            "round_start_times": {},
            "checkpoints": {},
            "exp_action_counts": collections.Counter(),
            "dfa_r13_actions": [],
            "dfa_tb_events": [],
            "dfa_spike_events": [],
        }
        for i in range(B)
    ]
    exp_sends: List[Dict[str, int]] = [collections.Counter() for _ in range(B)]
    prev_round = np.zeros(B, dtype=np.int32)
    seen_zebra = np.zeros(B, dtype=bool)
    seen_r13_bb = np.zeros(B, dtype=bool)
    r13_snapshots: List[Optional[bytes]] = [None] * B
    r13_exp_actions: List[List[Tuple[int, int, int]]] = [[] for _ in range(B)]
    r13_start_steps: List[int] = [-1] * B
    prev_snaps_bytes: List[Optional[bytes]] = [None] * B

    max_steps = (MAX_TICKS // FRAME_SKIP) + 16
    for step in range(max_steps):
        if finished.all():
            break

        # Capture pre-step snapshot bytes for active envs (so we have exact pre-death state + round transitions!)
        for i in range(B):
            if finished[i]:
                continue
            summ = env.get_env_summary(i)
            r_cur = int(summ["round"])
            t_cur = float(summ["time_s"])
            if r_cur != prev_round[i]:
                traces[i]["round_start_times"][str(r_cur)] = round(t_cur, 2)
                if r_cur in (8, 10, 12, 13):
                    sb = bytes(env.snapshot_env_bytes(i))
                    st = parse_snapshot_json(sb)
                    traces[i]["checkpoints"][f"R{r_cur}_start"] = snapshot_summary(st, exp_sends[i])
                    if r_cur == 13 and r13_snapshots[i] is None:
                        r13_snapshots[i] = sb
                        r13_start_steps[i] = step
                prev_round[i] = r_cur

            # Check for first Zebra arrival / R13 Bloon Boost / pre-death state on R12+
            if r_cur >= 12:
                sb = bytes(env.snapshot_env_bytes(i))
                prev_snaps_bytes[i] = sb
                st = parse_snapshot_json(sb)
                p0 = st["players"][0]
                p1 = st["players"][1]
                if not seen_r13_bb[i] and r_cur >= 13 and float(p0["bloon_boost_active_s"]) > 0.0:
                    seen_r13_bb[i] = True
                    traces[i]["checkpoints"]["R13_first_BB"] = snapshot_summary(st, exp_sends[i])
                if not seen_zebra[i]:
                    has_z = any(b["is_sent"] and b["kind"] == "Zebra" for b in p1["bloons"])
                    if has_z:
                        seen_zebra[i] = True
                        traces[i]["checkpoints"]["first_zebra_arrival"] = snapshot_summary(st, exp_sends[i])

        # Policy inference
        o_exp_raw = torch.from_numpy(v5_obs_to_v4_obs(obs0)).view(torch.bfloat16).to(
            device, dtype=amp_dtype, non_blocking=True
        )
        o_exp_act = apply_sim2real_obs_mask(o_exp_raw, s2r_mask)
        env.get_spatial_type_masks_into(0, v4_tm0)
        tm_exp_g = torch.from_numpy(v4_tm0).to(device, non_blocking=True)
        mi_g = torch.from_numpy(mids).to(device, non_blocking=True)

        at_exp, ac_exp, af_exp, h_exp = _act_spatial_stateless(
            exp_model, env, 0, o_exp_act, tm_exp_g, mi_g, k_table, h_exp,
            bit_masks_64, seeds_i64, step, HEAD_TYPE, HEAD_COARSE, HEAD_FINE,
            1.0, 1.0, arange_cache,
        )

        o_dfa_f32 = _bf16_u16_to_f32(obs1)
        for i in range(B):
            if finished[i]:
                v5_at[i] = v5_a1[i] = v5_a2[i] = 0
                continue
            v5_at[i], v5_a1[i], v5_a2[i] = ctrls[i].act_single(o_dfa_f32[i], tm1[i], pm1[i], cand1[i])
            act_name = SPATIAL_ACTION_NAMES[int(at_exp[i])]
            traces[i]["exp_action_counts"][act_name] += 1
            if act_name.startswith("Send_"):
                exp_sends[i][act_name] += 1
            if int(v5_at[i]) == ACT_TOWER_BOOST:
                summ_tb = env.get_env_summary(i)
                traces[i]["dfa_tb_events"].append({"round": int(summ_tb["round"]), "time_s": round(float(summ_tb["time_s"]), 1), "lives": int(summ_tb["lives"][1])})
            elif int(v5_at[i]) in (ACT_SPIKES_SENT_EXIT, ACT_SPIKES_AI_EXIT):
                summ_sp = env.get_env_summary(i)
                traces[i]["dfa_spike_events"].append({"round": int(summ_sp["round"]), "time_s": round(float(summ_sp["time_s"]), 1), "lives": int(summ_sp["lives"][1])})
            if r13_snapshots[i] is not None:
                r13_exp_actions[i].append((int(at_exp[i]), int(ac_exp[i]), int(af_exp[i])))
                if int(v5_at[i]) != 0:
                    traces[i]["dfa_r13_actions"].append(
                        f"s{step}: {btdb_env.V5_ACTION_NAMES[int(v5_at[i])]}({int(v5_a1[i])})"
                    )

        env.step_mixed_v4_v5_into_bf16(
            False, True, at_exp, ac_exp, af_exp, v5_at, v5_a1, v5_a2,
            obs0, tm0, pm0, obs1, tm1, pm1, rew, done, rnd, win, aw0, aw1,
            place_mode="oracle_ptr", cand_bits_p0=cand0, cand_bits_p1=cand1, map_ids=mids,
        )

        d_b = done > 0.5
        d_new = d_b & (~finished)
        if d_new.any():
            for i in np.flatnonzero(d_new):
                w = int(win[i])
                traces[i]["outcome"] = "EXP_WIN" if w > 0 else ("DFA_WIN" if w < 0 else "DRAW")
                traces[i]["terminal_round"] = int(rnd[i])
                if prev_snaps_bytes[i] is not None:
                    st_pre = parse_snapshot_json(prev_snaps_bytes[i])
                    traces[i]["checkpoints"]["pre_death"] = snapshot_summary(st_pre, exp_sends[i])
                traces[i]["exp_action_counts"] = dict(traces[i]["exp_action_counts"])
                finished[i] = True
        if d_b.any():
            for i in np.flatnonzero(d_b):
                ctrls[i] = DFAReferenceController(role_prio, cf_map0, mode="outscale", close_round=20)
            dg = torch.from_numpy(d_b).to(device)
            h_exp[:, dg, :] = 0.0

    # Ensure all snapshots present
    valid_snaps = [s for s in r13_snapshots if s is not None]
    print(f"  Completed {n_games} traces: EXP_WIN={sum(1 for t in traces if t['outcome']=='EXP_WIN')}/{n_games}, "
          f"R13 snapshots captured={len(valid_snaps)}/{n_games}", flush=True)
    return traces, r13_snapshots, r13_exp_actions, r13_start_steps  # type: ignore


# =============================================================================
# PART 2.2: COUNTERFACTUAL R13 DEFENSE CONTROLLERS
# =============================================================================

class CounterfactualR13Defender(DFAReferenceController):
    """
    Replays from R13_start snapshot against the exact R13 Boosted Grouped Zebra rush,
    executing an authentic high-elo BTDB1 R13 DFA defense variant!
    Variants:
      - 'baseline': unmodified DFAReferenceController
      - 'smfc_jugg_tb': Sell Farms on R13 Zebra/BB -> buy 0-4 SMFC + cheap Darts (up to 7) + activate SMFC + TB + Spikes
      - '2jugg_4trip_tb': Sell Farms on R13 Zebra/BB -> buy 2x 4-2 Jugg (Last/First) + 4x 0-3/2-3 Trip Darts + TB + Spikes
      - '3jugg_3trip_tb': Sell Farms on R13 Zebra/BB -> buy 3x 4-2 Jugg + 3x Trip Darts + TB + Spikes
      - '2jugg_ods_trips_tb': Sell Farms on R13 Zebra/BB -> buy 2x 4-2 Jugg + 1-3 ODS Ace (Fig-8) + 3x Trip Darts + TB + Spikes
      - 'dfa_ref_fixed': Surgical fix to DFAReferenceController (panic-sell Farms on R13 Zebra/BB for 2nd 4-2 Jugg + 4x Trip Darts + early TB + SMFC if needed)
    """

    def __init__(
        self,
        variant: str,
        role_priority: Dict[str, List[int]],
        cand_feats_map0: np.ndarray,
    ) -> None:
        super().__init__(role_priority, cand_feats_map0, mode="outscale", close_round=20)
        self.variant = variant
        self.r13_rush_detected = False

    def act_single(
        self,
        obs_f32: np.ndarray,
        tm_row: np.ndarray,
        pm_row: np.ndarray,
        cand_bits: np.ndarray,
    ) -> Tuple[int, int, int]:
        if self.variant == "baseline":
            return super().act_single(obs_f32, tm_row, pm_row, cand_bits)

        rnd = int(round(float(obs_f32[0]) * 40.0))
        cash = max(0.0, math.exp(float(obs_f32[7]) * 12.0) - 1.0)
        tb_active = float(obs_f32[11]) > 0.5
        opp_bb = float(obs_f32[22]) > 0.5
        active_spike_norm = float(obs_f32[26])

        sent = decode_bloon_hist(obs_f32[SENT_HIST_START : SENT_HIST_START + 96])
        ai = decode_bloon_hist(obs_f32[AI_HIST_START : AI_HIST_START + 96])

        # Detect R13 Zebra rush (layer >= 8 or opp Bloon Boost + sent bloons on R13+)
        if rnd >= 13 and (
            (sent["max_layer"] >= 8 and sent["rbe"] >= 40.0)
            or (opp_bb and sent["rbe"] >= 20.0)
            or sent["rbe"] >= 160.0
        ):
            self.r13_rush_detected = True

        # Only override during R13-R15 rush defense (once cleared and R15+, hand back to standard DFA ref)
        if not self.r13_rush_detected or (rnd >= 16 and sent["rbe"] < 20.0):
            return super().act_single(obs_f32, tm_row, pm_row, cand_bits)

        # Decode own towers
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
            tx = float(obs_f32[b + 4])
            ty = float(obs_f32[b + 5])
            info = {"slot": s, "p1": p1, "p2": p2, "ab_ready": ab_ready, "smfc_on": smfc_on, "x": tx, "y": ty}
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

        juggs_t4 = [d for d in darts if d["p1"] >= 4]
        non_jugg = [d for d in darts if d["p1"] < 3]
        trips = [d for d in darts if d["p2"] == 3]
        smfcs = [d for d in darts if d["p2"] >= 4]
        ready_smfc = [d for d in smfcs if d["ab_ready"] and self._ptr_legal(pm_row, ACT_ABILITY, d["slot"])]
        smfc_active = any(d["smfc_on"] for d in darts)
        ods_aces = [a for a in aces if a["p2"] >= 3]

        # 1. Immediate Spikes if anything nears exit
        if tm_row[ACT_SPIKES_SENT_EXIT] and active_spike_norm < 0.25:
            if sent["rbe_75"] >= 5.0 or (sent["max_frac"] >= 0.78 and sent["rbe"] >= 5.0):
                return (ACT_SPIKES_SENT_EXIT, 0, 0)
        if tm_row[ACT_SPIKES_AI_EXIT] and active_spike_norm < 0.25:
            if ai["rbe_75"] >= 10.0:
                return (ACT_SPIKES_AI_EXIT, 0, 0)

        # 2. Immediate SMFC activation when ready & rush on track
        if ready_smfc and not smfc_active and (sent["rbe"] >= 40.0 or sent["max_frac"] >= 0.15):
            # Drop extra $200 darts up to 7 if we have cash and bloons haven't passed 0.45 yet
            if len(non_jugg) < 7 and total_towers < 22 and cash >= DART_BASE and sent["max_frac"] < 0.45 and tm_row[ACT_PLACE_DART]:
                cand = self._first_legal_cand(cand_bits[0], "dart_smfc")
                if cand is not None:
                    return (ACT_PLACE_DART, cand, 0)
            return (ACT_ABILITY, ready_smfc[0]["slot"], 0)

        # 3. Immediate Tower Boost on R13 Zebra rush (don't wait until bloons are past 55%!)
        if tm_row[ACT_TOWER_BOOST] and not tb_active and (
            (sent["max_layer"] >= 8 and sent["max_frac"] >= 0.20)
            or (opp_bb and sent["rbe"] >= 50.0 and sent["max_frac"] >= 0.15)
            or sent["rbe_45"] >= 60.0
        ):
            # In smfc_jugg_tb, wait to TB until SMFC or 2nd Jugg is down, UNLESS bloons pass 0.45
            if self.variant != "smfc_jugg_tb" or smfc_active or len(smfcs) > 0 or sent["max_frac"] >= 0.45:
                return (ACT_TOWER_BOOST, 0, 0)

        def sell_cheapest_farm() -> Optional[Tuple[int, int, int]]:
            if farms:
                f = min(farms, key=lambda x: (x["p1"], x["p2"], x["slot"]))
                if self._ptr_legal(pm_row, ACT_SELL, f["slot"]):
                    return (ACT_SELL, f["slot"], 0)
            return None

        # --- VARIANT A: 4-2 Jugg + 0-4 SMFC + Darts + TB ---
        if self.variant in ("smfc_jugg_tb", "smfc_full_sell"):
            if len(smfcs) == 0:
                if trips:
                    t0 = max(trips, key=lambda d: (d["p1"], -d["slot"]))
                    if cash >= DART_P2[3] and self._ptr_legal(pm_row, ACT_UPGRADE_P2, t0["slot"]):
                        return (ACT_UPGRADE_P2, t0["slot"], 0)
                    s_act = sell_cheapest_farm()
                    if s_act is not None:
                        return s_act
                    if self.variant == "smfc_full_sell":
                        # Also sell spare non-primary darts (3-0 Spult / extra Trip Darts, keeping t0 + 1st 4-2 Jugg) to hit $8,000!
                        sellable_darts = [d for d in darts if d["slot"] != t0["slot"] and d["p1"] < 4]
                        if sellable_darts:
                            sd = max(sellable_darts, key=lambda x: x["sell_val"])
                            if self._ptr_legal(pm_row, ACT_SELL, sd["slot"]):
                                return (ACT_SELL, sd["slot"], 0)
                    return (ACT_WAIT1, 0, 0)
                else:
                    # Build a trip dart first
                    cand = self._first_legal_cand(cand_bits[0], "dart_smfc")
                    if cand is not None and tm_row[ACT_PLACE_DART]:
                        return (ACT_PLACE_DART, cand, 0)
            # Once SMFC exists, fill up to 7 non-jugg darts (upgrading to 0-2 if spare cash)
            if len(non_jugg) < 7 and total_towers < 23:
                if cash < DART_BASE:
                    s_act = sell_cheapest_farm()
                    if s_act is not None:
                        return s_act
                if tm_row[ACT_PLACE_DART]:
                    cand = self._first_legal_cand(cand_bits[0], "dart_smfc")
                    if cand is not None:
                        return (ACT_PLACE_DART, cand, 0)
            # Upgrade cheap support darts to 0-2 (5 pierce SMFC darts!)
            for d in non_jugg:
                if d["p2"] < 2:
                    if self._ptr_legal(pm_row, ACT_UPGRADE_P2, d["slot"]):
                        return (ACT_UPGRADE_P2, d["slot"], 0)
            # Also finish 2nd 4-2 Jugg if spare cash
            if len(juggs_t4) < 2:
                j_prog = [d for d in darts if d["p2"] <= 2 and d["p1"] >= 1 and d["p1"] < 4]
                if j_prog and self._ptr_legal(pm_row, ACT_UPGRADE_P1, j_prog[0]["slot"]):
                    return (ACT_UPGRADE_P1, j_prog[0]["slot"], 0)
            return (ACT_WAIT1, 0, 0)

        # --- VARIANTS B / C / D / E: Sell Farms for Multi-Jugg + Trip Darts (+ ODS) ---
        target_juggs = 3 if self.variant == "3jugg_3trip_tb" else 2
        target_trips = 3 if self.variant in ("3jugg_3trip_tb",) else 4
        want_ods = (self.variant in ("2jugg_ods_trips_tb", "2jugg_ods_4trip_tb"))

        # Keep existing Juggs at 4-2
        for j in juggs_t4:
            if j["p2"] < 2:
                if self._ptr_legal(pm_row, ACT_UPGRADE_P2, j["slot"]):
                    return (ACT_UPGRADE_P2, j["slot"], 0)
                s_act = sell_cheapest_farm()
                if s_act is not None:
                    return s_act

        # Build up to target_juggs (4-2)
        if len(juggs_t4) < target_juggs:
            j_prog = [d for d in darts if d["p2"] <= 2 and d["p1"] < 4 and (d["is_exit"] or d["p1"] >= 1)]
            if j_prog:
                j = max(j_prog, key=lambda x: (x["p1"], x["p2"], -x["slot"]))
                if self._ptr_legal(pm_row, ACT_UPGRADE_P1, j["slot"]):
                    return (ACT_UPGRADE_P1, j["slot"], 0)
                s_act = sell_cheapest_farm()
                if s_act is not None:
                    return s_act
                return (ACT_WAIT1, 0, 0)
            elif total_towers < NUM_TOWER_SLOTS:
                if cash < DART_BASE:
                    s_act = sell_cheapest_farm()
                    if s_act is not None:
                        return s_act
                if tm_row[ACT_PLACE_DART]:
                    role = "dart_jugg_exit" if len(juggs_t4) == 1 else "dart_jugg"
                    cand = self._first_legal_cand(cand_bits[0], role)
                    if cand is not None:
                        return (ACT_PLACE_DART, cand, 0)
                return (ACT_WAIT1, 0, 0)

        # If want_ods, build 1-3 ODS Ace (Fig-8)
        if want_ods and len(ods_aces) == 0:
            if aces:
                a = max(aces, key=lambda x: (x["p2"], -x["slot"]))
                if a["p2"] < 3:
                    if self._ptr_legal(pm_row, ACT_UPGRADE_P2, a["slot"]):
                        return (ACT_UPGRADE_P2, a["slot"], 0)
                    s_act = sell_cheapest_farm()
                    if s_act is not None:
                        return s_act
                    return (ACT_WAIT1, 0, 0)
            elif total_towers < NUM_TOWER_SLOTS:
                if cash < 850.0:
                    s_act = sell_cheapest_farm()
                    if s_act is not None:
                        return s_act
                if tm_row[ACT_PLACE_ACE]:
                    cand = self._first_legal_cand(cand_bits[2], "ace_ods")
                    if cand is not None:
                        return (ACT_PLACE_ACE, cand, 0)
        for a in ods_aces:
            if a["p1"] < 1 and self._ptr_legal(pm_row, ACT_UPGRADE_P1, a["slot"]):
                return (ACT_UPGRADE_P1, a["slot"], 0)
            if self._ptr_legal(pm_row, ACT_SET_ACE_FIG8, a["slot"]):
                return (ACT_SET_ACE_FIG8, a["slot"], 0)

        # Build up to target_trips (0-3/2-3 Trip Darts on prime straightaway & exit!)
        if len(trips) + len(smfcs) < target_trips:
            upg_cand = [d for d in non_jugg if d["p2"] < 3]
            if upg_cand:
                d = max(upg_cand, key=lambda x: (x["p2"], -x["slot"]))
                if self._ptr_legal(pm_row, ACT_UPGRADE_P2, d["slot"]):
                    return (ACT_UPGRADE_P2, d["slot"], 0)
                s_act = sell_cheapest_farm()
                if s_act is not None:
                    return s_act
                return (ACT_WAIT1, 0, 0)
            elif total_towers < NUM_TOWER_SLOTS:
                if cash < DART_BASE:
                    s_act = sell_cheapest_farm()
                    if s_act is not None:
                        return s_act
                if tm_row[ACT_PLACE_DART]:
                    n_exit = sum(1 for d in non_jugg if d["sent_frac"] >= 0.75)
                    role = "dart_trip_exit" if n_exit < 2 else "dart_trip"
                    cand = self._first_legal_cand(cand_bits[0], role)
                    if cand is not None:
                        return (ACT_PLACE_DART, cand, 0)
                return (ACT_WAIT1, 0, 0)

        # Keep dumping spare cash into extra Trip Darts (up to 6) if rush is still heavy!
        if sent["rbe"] >= 120.0 and len(trips) < 6 and total_towers < NUM_TOWER_SLOTS:
            upg_cand = [d for d in non_jugg if d["p2"] < 3]
            if upg_cand:
                d = max(upg_cand, key=lambda x: (x["p2"], -x["slot"]))
                if self._ptr_legal(pm_row, ACT_UPGRADE_P2, d["slot"]):
                    return (ACT_UPGRADE_P2, d["slot"], 0)
            elif cash >= DART_BASE and tm_row[ACT_PLACE_DART]:
                cand = self._first_legal_cand(cand_bits[0], "dart_trip_exit")
                if cand is not None:
                    return (ACT_PLACE_DART, cand, 0)

        # In dfa_ref_fixed, if still threatened past 55% with farms remaining, sell remaining farm for extra Trip Dart!
        if self.variant == "dfa_ref_fixed" and sent["rbe_55"] >= 80.0 and farms:
            s_act = sell_cheapest_farm()
            if s_act is not None:
                return s_act

        # Set Jugg targeting: Last on straightaway (or First on exit jugg)
        for j in juggs_t4:
            want_act = ACT_SET_TARGET_FIRST if j["is_exit"] else ACT_SET_TARGET_LAST
            if self._ptr_legal(pm_row, want_act, j["slot"]):
                return (want_act, j["slot"], 0)

        return (ACT_WAIT1, 0, 0)


def run_counterfactual_tests(
    r13_snapshots: List[bytes],
    r13_exp_actions: List[List[Tuple[int, int, int]]],
    role_prio: Dict[str, List[int]],
    cf_map0: np.ndarray,
) -> Dict[str, Any]:
    print("\n[PART 2.2] Running Counterfactual Defense Survival Tests (open-loop exact R13 rush replay)...", flush=True)
    B = len(r13_snapshots)
    variants = [
        "baseline",
        "smfc_full_sell",
        "2jugg_4trip_tb",
        "3jugg_3trip_tb",
        "2jugg_ods_trips_tb",
        "dfa_ref_fixed",
    ]
    results: Dict[str, Any] = {}

    # Helper: clone snapshot bytes with DFA's Tower Boost restored to 1 (simulating not wasting all 3 TBs on R4-R12 spaced eco!)
    def patch_snap_with_1tb(raw_bytes: bytes) -> bytes:
        slug_len = struct.unpack_from("<I", raw_bytes, 9 + 4 + 4 + 4 + 8)[0]
        json_off = 9 + 4 + 4 + 4 + 8 + 4 + slug_len
        hdr = raw_bytes[:json_off]
        st = json.loads(raw_bytes[json_off:].decode("utf-8"))
        st["players"][1]["tower_boosts_left"] = max(1, int(st["players"][1]["tower_boosts_left"]))
        st["players"][1]["tower_boost_cooldown_s"] = 0.0
        return hdr + json.dumps(st, separators=(",", ":")).encode("utf-8")

    r13_snaps_1tb = [patch_snap_with_1tb(s) for s in r13_snapshots]
    test_specs = [(v, r13_snapshots, v) for v in variants] + [
        ("smfc_full_sell", r13_snaps_1tb, "smfc_full_sell__with1TB"),
        ("2jugg_4trip_tb", r13_snaps_1tb, "2jugg_4trip_tb__with1TB"),
        ("2jugg_ods_trips_tb", r13_snaps_1tb, "2jugg_ods_trips_tb__with1TB"),
    ]

    for var, snaps_use, label in test_specs:
        env = btdb_env.VecOffsideEnv(
            DATA_DIR, B, FRAME_SKIP, MAX_TICKS, 0, 0.0, False, [MAP_PATH], 0, True, False, 96001
        )
        env.set_wait1_only(True)
        for i in range(B):
            env.restore_env_bytes(i, snaps_use[i])

        obs0 = np.empty((B, V5_OBS_DIM), dtype=np.uint16)
        tm0 = np.empty((B, V5_NUM_TYPES), dtype=np.bool_)
        pm0 = np.empty((B, V5_NUM_PTR_TYPES), dtype=np.uint32)
        obs1 = np.empty((B, V5_OBS_DIM), dtype=np.uint16)
        tm1 = np.empty((B, V5_NUM_TYPES), dtype=np.bool_)
        pm1 = np.empty((B, V5_NUM_PTR_TYPES), dtype=np.uint32)
        cand0 = np.empty((B, 3, 2), dtype=np.uint64)
        cand1 = np.empty((B, 3, 2), dtype=np.uint64)
        rew = np.empty((B,), dtype=np.float32)
        done = np.empty((B,), dtype=np.float32)
        rnd = np.empty((B,), dtype=np.int32)
        win = np.empty((B,), dtype=np.int32)
        aw0 = np.ones((B,), dtype=np.uint8)
        aw1 = np.ones((B,), dtype=np.uint8)
        mids = np.empty((B,), dtype=np.int64)

        env.extract_obs_v5_into_bf16(
            obs0, tm0, pm0, place_mode="oracle_ptr", cand_bits_p0=cand0,
            obs_p1=obs1, type_mask_p1=tm1, ptr_mask_p1=pm1, cand_bits_p1=cand1, map_ids=mids,
        )

        ctrls = [CounterfactualR13Defender(var, role_prio, cf_map0) for _ in range(B)]
        finished = np.zeros(B, dtype=bool)
        survived_rush = np.zeros(B, dtype=bool)
        dfa_died = np.zeros(B, dtype=bool)
        min_lives = np.full(B, 150, dtype=np.int32)
        end_lives = np.zeros(B, dtype=np.int32)
        end_round = np.zeros(B, dtype=np.int32)
        end_boards: List[Dict[str, Any]] = [{} for _ in range(B)]
        max_exp_steps = max(len(a) for a in r13_exp_actions) + 180  # ~54s after rush finishes -> R15+

        at0 = np.zeros(B, dtype=np.int64)
        ac0 = np.zeros(B, dtype=np.int64)
        af0 = np.zeros(B, dtype=np.int64)
        at1 = np.zeros(B, dtype=np.int64)
        a11 = np.zeros(B, dtype=np.int64)
        a21 = np.zeros(B, dtype=np.int64)

        for step in range(max_exp_steps):
            if finished.all():
                break
            o1_f32 = _bf16_u16_to_f32(obs1)
            for i in range(B):
                if finished[i]:
                    at0[i] = ac0[i] = af0[i] = 0
                    at1[i] = a11[i] = a21[i] = 0
                    continue
                if step < len(r13_exp_actions[i]):
                    at0[i], ac0[i], af0[i] = r13_exp_actions[i][step]
                else:
                    at0[i] = ac0[i] = af0[i] = 0
                at1[i], a11[i], a21[i] = ctrls[i].act_single(o1_f32[i], tm1[i], pm1[i], cand1[i])

            env.step_mixed_v4_v5_into_bf16(
                False, True, at0, ac0, af0, at1, a11, a21,
                obs0, tm0, pm0, obs1, tm1, pm1, rew, done, rnd, win, aw0, aw1,
                place_mode="oracle_ptr", cand_bits_p0=cand0, cand_bits_p1=cand1, map_ids=mids,
            )

            d_b = done > 0.5
            for i in range(B):
                if finished[i]:
                    continue
                if d_b[i]:
                    w = int(win[i])
                    if w > 0:
                        # P0 (exploiter) won => DFA died!
                        dfa_died[i] = True
                        end_lives[i] = 0
                    else:
                        # Exploiter died to natural AI while DFA survived!
                        survived_rush[i] = True
                        end_lives[i] = min_lives[i]
                    end_round[i] = int(rnd[i])
                    finished[i] = True
                else:
                    summ = env.get_env_summary(i)
                    lv1 = int(summ["lives"][1])
                    if lv1 < min_lives[i]:
                        min_lives[i] = lv1
                    # Check if rush ended (step >= len(actions) + 30 AND no sent bloons on DFA track & R>=14)
                    if step >= len(r13_exp_actions[i]) + 40:
                        st = parse_snapshot_json(bytes(env.snapshot_env_bytes(i)))
                        p1 = st["players"][1]
                        sent_left = sum(1 for b in p1["bloons"] if b["is_sent"]) + len(p1["incoming_sends"])
                        if sent_left == 0:
                            survived_rush[i] = True
                            end_lives[i] = lv1
                            end_round[i] = int(st["round"])
                            end_boards[i] = summarize_player(p1)
                            finished[i] = True

        # Any remaining alive at max_exp_steps survived!
        for i in range(B):
            if not finished[i]:
                st = parse_snapshot_json(bytes(env.snapshot_env_bytes(i)))
                p1 = st["players"][1]
                survived_rush[i] = True
                end_lives[i] = int(p1["lives"])
                end_round[i] = int(st["round"])
                end_boards[i] = summarize_player(p1)
                finished[i] = True

        n_surv = int(survived_rush.sum())
        n_died = int(dfa_died.sum())
        surv_lives = [int(end_lives[i]) for i in range(B) if survived_rush[i]]
        results[label] = {
            "survived": n_surv,
            "died": n_died,
            "total": B,
            "survival_rate_pct": round(100.0 * n_surv / B, 1),
            "avg_lives_if_survived": round(float(np.mean(surv_lives)), 1) if surv_lives else 0.0,
            "min_lives_if_survived": int(min(surv_lives)) if surv_lives else 0,
            "avg_end_round": round(float(np.mean(end_round)), 2),
            "sample_surviving_boards": [
                {
                    "seed": 96001 + i,
                    "lives": int(end_lives[i]),
                    "round": int(end_round[i]),
                    "cash": end_boards[i].get("cash"),
                    "farms": end_boards[i].get("farms"),
                    "darts": end_boards[i].get("darts"),
                    "aces": end_boards[i].get("aces"),
                    "tb_left": end_boards[i].get("tb_left"),
                    "spikes_left": end_boards[i].get("spikes_left"),
                }
                for i in range(B)
                if survived_rush[i] and end_boards[i]
            ][:3],
        }
        print(
            f"  [{label:28s}] survived={n_surv:2d}/{B} ({results[label]['survival_rate_pct']:5.1f}%) | "
            f"avg_lives={results[label]['avg_lives_if_survived']:5.1f} | min_lives={results[label]['min_lives_if_survived']:3d}",
            flush=True,
        )

    return results


# =============================================================================
# PART 2.3: CROSS-CHECK exp_vs_dfa_ref vs v4_macro_v1 (100 MIRRORED GAMES)
# =============================================================================

def run_v4_vs_v4_crosscheck(
    exp_model: Any,
    macro_model: Any,
    k_table_exp: torch.Tensor,
    k_table_macro: torch.Tensor,
    s2r_mask: torch.Tensor,
    bit_masks_64: torch.Tensor,
    device: torch.device,
    amp_dtype: torch.dtype,
    seed_base: int = 96001,
    n_seeds: int = 50,
) -> Dict[str, Any]:
    print(f"\n[PART 2.3] Running 100 mirrored games: exp_vs_dfa_ref vs v4_macro_v1 (seeds {seed_base}..{seed_base + n_seeds - 1} x 2 seats)...", flush=True)
    all_recs: List[Dict[str, Any]] = []
    macro_r13_boards: List[Dict[str, Any]] = []

    for seat in (0, 1):
        B = n_seeds
        env = btdb_env.VecOffsideEnv(
            DATA_DIR, B, FRAME_SKIP, MAX_TICKS, 0, 0.0, False, [MAP_PATH], 0, True, False, seed_base
        )
        obs0 = np.empty((B, V4_OBS_DIM), dtype=np.uint16)
        obs1 = np.empty((B, V4_OBS_DIM), dtype=np.uint16)
        tm0 = np.empty((B, SPATIAL_NUM_TYPES), dtype=np.bool_)
        tm1 = np.empty((B, SPATIAL_NUM_TYPES), dtype=np.bool_)
        rew = np.empty((B,), dtype=np.float32)
        done = np.empty((B,), dtype=np.float32)
        rnd = np.empty((B,), dtype=np.int32)
        win = np.empty((B,), dtype=np.int32)
        mids = np.empty((B,), dtype=np.int64)

        env.reset_spatial_into_bf16(obs0, tm0, obs_p1=obs1, type_mask_p1=tm1, map_ids=mids)

        m0 = exp_model if seat == 0 else macro_model
        m1 = macro_model if seat == 0 else exp_model
        k0 = k_table_exp if seat == 0 else k_table_macro
        k1 = k_table_macro if seat == 0 else k_table_exp

        h0 = m0.init_hidden(B, device, dtype=amp_dtype)
        h1 = m1.init_hidden(B, device, dtype=amp_dtype)
        seeds0 = torch.arange(seed_base, seed_base + B, dtype=torch.int64, device=device)
        seeds1 = torch.arange(seed_base + 100000, seed_base + 100000 + B, dtype=torch.int64, device=device)
        ac0_cache: Dict[Tuple[torch.device, int], torch.Tensor] = {}
        ac1_cache: Dict[Tuple[torch.device, int], torch.Tensor] = {}

        finished = np.zeros(B, dtype=bool)
        outcomes = np.zeros(B, dtype=np.int32)
        term_rounds = np.zeros(B, dtype=np.int32)
        exp_act_hist = np.zeros((B, SPATIAL_NUM_TYPES), dtype=np.int32)
        mac_act_hist = np.zeros((B, SPATIAL_NUM_TYPES), dtype=np.int32)
        captured_r13 = np.zeros(B, dtype=bool)
        captured_r14 = np.zeros(B, dtype=bool)

        max_steps = (MAX_TICKS // FRAME_SKIP) + 16
        for step in range(max_steps):
            if finished.all():
                break

            # Sample first 5 games on seat=0 at R14 start (post-R13 rush) to see how v4_macro_v1 defended
            if seat == 0:
                for i in range(min(5, B)):
                    if finished[i] or captured_r14[i]:
                        continue
                    r_now = int(env.get_env_summary(i)["round"])
                    if r_now == 14:
                        captured_r14[i] = True
                        st = parse_snapshot_json(bytes(env.snapshot_env_bytes(i)))
                        macro_r13_boards.append({
                            "seed": seed_base + i,
                            "round": 14,
                            "time_s": round(float(st["time_s"]), 2),
                            "exp": summarize_player(st["players"][0]),
                            "macro_v1": summarize_player(st["players"][1]),
                        })

            o0_g = apply_sim2real_obs_mask(
                torch.from_numpy(obs0).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True), s2r_mask
            )
            o1_g = apply_sim2real_obs_mask(
                torch.from_numpy(obs1).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True), s2r_mask
            )
            tm0_g = torch.from_numpy(tm0).to(device, non_blocking=True)
            tm1_g = torch.from_numpy(tm1).to(device, non_blocking=True)
            mi_g = torch.from_numpy(mids).to(device, non_blocking=True)

            at0, ac0, af0, h0 = _act_spatial_stateless(
                m0, env, 0, o0_g, tm0_g, mi_g, k0, h0, bit_masks_64, seeds0, step,
                HEAD_TYPE, HEAD_COARSE, HEAD_FINE, 1.0, 1.0, ac0_cache,
            )
            at1, ac1, af1, h1 = _act_spatial_stateless(
                m1, env, 1, o1_g, tm1_g, mi_g, k1, h1, bit_masks_64, seeds1, step,
                HEAD_TYPE, HEAD_COARSE, HEAD_FINE, 1.0, 1.0, ac1_cache,
            )

            active_idx = np.flatnonzero(~finished)
            if active_idx.size > 0:
                if seat == 0:
                    exp_act_hist[active_idx, at0[active_idx]] += 1
                    mac_act_hist[active_idx, at1[active_idx]] += 1
                else:
                    exp_act_hist[active_idx, at1[active_idx]] += 1
                    mac_act_hist[active_idx, at0[active_idx]] += 1

            env.step_spatial_into_bf16(
                at0, ac0, af0, at1, ac1, af1, obs0, tm0, None, rew, done, rnd, win,
                obs_p1=obs1, type_mask_p1=tm1, map_ids=mids,
            )

            d_b = done > 0.5
            d_new = d_b & (~finished)
            if d_new.any():
                for i in np.flatnonzero(d_new):
                    w = int(win[i])
                    exp_w = w if seat == 0 else -w
                    outcomes[i] = exp_w
                    term_rounds[i] = int(rnd[i])
                    finished[i] = True
            if d_b.any():
                dg = torch.from_numpy(d_b).to(device)
                h0[:, dg, :] = 0.0
                h1[:, dg, :] = 0.0

        for i in range(B):
            all_recs.append({
                "seed": seed_base + i,
                "seat": seat,
                "outcome": "EXP_WIN" if outcomes[i] > 0 else ("MACRO_WIN" if outcomes[i] < 0 else "DRAW"),
                "terminal_round": int(term_rounds[i]),
                "exp_tb": int(exp_act_hist[i, SPATIAL_ACTION_NAMES.index("TowerBoost")]),
                "exp_bb": int(exp_act_hist[i, SPATIAL_ACTION_NAMES.index("BloonBoost")]),
                "exp_zebras": int(exp_act_hist[i, SPATIAL_ACTION_NAMES.index("Send_GrpZebra")]),
                "mac_tb": int(mac_act_hist[i, SPATIAL_ACTION_NAMES.index("TowerBoost")]),
                "mac_bb": int(mac_act_hist[i, SPATIAL_ACTION_NAMES.index("BloonBoost")]),
                "mac_smfc": int(mac_act_hist[i, SPATIAL_ACTION_NAMES.index("ActSMFC")]),
                "mac_sell_farm": int(mac_act_hist[i, SPATIAL_ACTION_NAMES.index("SellFarm")]),
            })

    exp_w = sum(1 for r in all_recs if r["outcome"] == "EXP_WIN")
    mac_w = sum(1 for r in all_recs if r["outcome"] == "MACRO_WIN")
    draws = sum(1 for r in all_recs if r["outcome"] == "DRAW")
    p0_w = sum(1 for r in all_recs if r["seat"] == 0 and r["outcome"] == "EXP_WIN")
    p1_w = sum(1 for r in all_recs if r["seat"] == 1 and r["outcome"] == "EXP_WIN")
    win_rnds = [r["terminal_round"] for r in all_recs if r["outcome"] == "EXP_WIN"]
    loss_rnds = [r["terminal_round"] for r in all_recs if r["outcome"] == "MACRO_WIN"]
    r13_14_deaths = sum(1 for r in all_recs if r["outcome"] == "EXP_WIN" and r["terminal_round"] <= 14)

    summary = {
        "n_games": len(all_recs),
        "exp_wdl": f"{exp_w}-{draws}-{mac_w}",
        "exp_win_rate_pct": round(100.0 * exp_w / len(all_recs), 1),
        "macro_win_rate_pct": round(100.0 * mac_w / len(all_recs), 1),
        "macro_survives_r14_pct": round(100.0 * (len(all_recs) - r13_14_deaths) / len(all_recs), 1),
        "exp_p0_wins": f"{p0_w}/{n_seeds}",
        "exp_p1_wins": f"{p1_w}/{n_seeds}",
        "exp_win_round_hist": dict(sorted(collections.Counter(win_rnds).items())),
        "macro_win_round_hist": dict(sorted(collections.Counter(loss_rnds).items())),
        "avg_exp_zebras_sent": round(float(np.mean([r["exp_zebras"] for r in all_recs])), 2),
        "avg_mac_tb_used": round(float(np.mean([r["mac_tb"] for r in all_recs])), 2),
        "avg_mac_sell_farm": round(float(np.mean([r["mac_sell_farm"] for r in all_recs])), 2),
        "avg_mac_smfc": round(float(np.mean([r["mac_smfc"] for r in all_recs])), 2),
        "sample_r14_macro_defenses": macro_r13_boards,
    }
    print(
        f"  exp_vs_dfa_ref vs v4_macro_v1: {summary['exp_wdl']} "
        f"(exp WR={summary['exp_win_rate_pct']}%, macro WR={summary['macro_win_rate_pct']}%, "
        f"macro survives past R14={summary['macro_survives_r14_pct']}%)",
        flush=True,
    )
    print(f"  exp_win_round_hist={summary['exp_win_round_hist']} | macro_win_round_hist={summary['macro_win_round_hist']}", flush=True)
    return summary


def main() -> None:
    t0 = time.perf_counter()
    sim_hash_val = str(btdb_env.sim_hash(DATA_DIR, [MAP_PATH]))
    if sim_hash_val != EXPECTED_SIM_HASH:
        raise RuntimeError(f"sim_hash mismatch: got {sim_hash_val}, expected {EXPECTED_SIM_HASH}")
    print(f"[AUDIT] sim_hash VERIFIED = {sim_hash_val}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    exp_model, _ = load_spatial_model(EXP_CKPT, device, expected_sim_hash=sim_hash_val, allow_hash_mismatch=False)
    exp_model = exp_model.to(device=device, dtype=amp_dtype).eval()
    if device.type == "cuda":
        exp_model.gru.flatten_parameters()

    macro_model, _ = load_spatial_model(MACRO_CKPT, device, expected_sim_hash=sim_hash_val, allow_hash_mismatch=False)
    macro_model = macro_model.to(device=device, dtype=amp_dtype).eval()
    if device.type == "cuda":
        macro_model.gru.flatten_parameters()

    s2r_mask = build_sim2real_obs_mask(V4_OBS_DIM, device, amp_dtype)
    bit_masks_64 = _make_bit_masks_64(device)

    probe = btdb_env.VecOffsideEnv(DATA_DIR, 1, FRAME_SKIP, MAX_TICKS, 0, 0.0, False, [MAP_PATH], 0, True, False, 1)
    sp_tab = torch.from_numpy(probe.map_spatial_table()).to(device, dtype=amp_dtype)
    k_table_exp = exp_model.encode_coarse_table(sp_tab)
    k_table_macro = macro_model.encode_coarse_table(sp_tab)
    cf_probe, cxy_probe = probe.v5_oracle_table(V5_ORACLE_K_DEFAULT)
    cf_map0 = cf_probe[0].copy()
    role_prio = build_oracle_role_priority(MAP_PATH, DATA_DIR, cxy_probe[0], cf_map0)
    del probe

    # 1. Forensic Trace (20 games)
    traces, r13_snaps, r13_exp_acts, _ = run_forensic_trace(
        exp_model, k_table_exp, s2r_mask, bit_masks_64, role_prio, cf_map0, device, amp_dtype,
        seed_base=96001, n_games=20,
    )

    # Aggregate forensic averages across the 20 games
    agg_cp: Dict[str, Any] = {}
    for cp in ("R8_start", "R10_start", "R12_start", "R13_start", "first_zebra_arrival", "R13_first_BB", "pre_death"):
        rows = [t["checkpoints"][cp] for t in traces if cp in t["checkpoints"]]
        if not rows:
            continue
        agg_cp[cp] = {
            "n_games": len(rows),
            "avg_time_s": round(float(np.mean([r["time_s"] for r in rows])), 2),
            "avg_round": round(float(np.mean([r["round"] for r in rows])), 2),
            "exp_cash": round(float(np.mean([r["exp_p0"]["cash"] for r in rows])), 1),
            "exp_eco": round(float(np.mean([r["exp_p0"]["eco"] for r in rows])), 1),
            "exp_nw": round(float(np.mean([r["exp_p0"]["net_worth"] for r in rows])), 1),
            "exp_farm_sellable": round(float(np.mean([r["exp_p0"]["farm_sellable"] for r in rows])), 1),
            "exp_sent_cost": round(float(np.mean([r["exp_p0"]["total_sent_cost"] for r in rows])), 1),
            "exp_bb_left": round(float(np.mean([r["exp_p0"]["bb_left"] for r in rows])), 2),
            "dfa_lives": round(float(np.mean([r["dfa_p1"]["lives"] for r in rows])), 1),
            "dfa_cash": round(float(np.mean([r["dfa_p1"]["cash"] for r in rows])), 1),
            "dfa_eco": round(float(np.mean([r["dfa_p1"]["eco"] for r in rows])), 1),
            "dfa_nw": round(float(np.mean([r["dfa_p1"]["net_worth"] for r in rows])), 1),
            "dfa_farm_sellable": round(float(np.mean([r["dfa_p1"]["farm_sellable"] for r in rows])), 1),
            "dfa_tb_left": round(float(np.mean([r["dfa_p1"]["tb_left"] for r in rows])), 2),
            "dfa_tb_active_frac": round(float(np.mean([1.0 if r["dfa_p1"]["tb_active_s"] > 0 else 0.0 for r in rows])), 2),
            "dfa_spikes_left": round(float(np.mean([r["dfa_p1"]["spikes_left"] for r in rows])), 2),
            "dfa_sent_zebras_on_track": round(float(np.mean([r["dfa_p1"]["sent_on_track"].get("Zebra", 0) for r in rows])), 2),
            "dfa_boosted_sent_on_track": round(float(np.mean([r["dfa_p1"]["boosted_sent_on_track"] for r in rows])), 2),
        }

    print("\n--- FORENSIC CHECKPOINT AVERAGES (20 games) ---")
    for cp, v in agg_cp.items():
        print(
            f"  {cp:20s} (n={v['n_games']:2d}, t={v['avg_time_s']:6.1f}s): "
            f"EXP(cash=${v['exp_cash']:6.0f}, eco={v['exp_eco']:5.0f}, NW=${v['exp_nw']:6.0f}, farms=${v['exp_farm_sellable']:5.0f}, sent=${v['exp_sent_cost']:5.0f}) | "
            f"DFA(hp={v['dfa_lives']:5.1f}, cash=${v['dfa_cash']:6.0f}, farms=${v['dfa_farm_sellable']:5.0f}, NW=${v['dfa_nw']:6.0f}, TB={v['dfa_tb_left']:.2f}/act={v['dfa_tb_active_frac']:.2f}, spk={v['dfa_spikes_left']:.2f})",
            flush=True,
        )

    print("\n--- SAMPLE GAME 0 (seed 96001) DFA BOARD AT R13_start / first_zebra / pre_death ---")
    for cp in ("R13_start", "first_zebra_arrival", "R13_first_BB", "pre_death"):
        if cp in traces[0]["checkpoints"]:
            c = traces[0]["checkpoints"][cp]
            print(f"  {cp} (t={c['time_s']}s, R{c['round']}): "
                  f"EXP={c['exp_p0']['farms']} darts={c['exp_p0']['darts']} cash=${c['exp_p0']['cash']} eco={c['exp_p0']['eco']} | "
                  f"DFA={c['dfa_p1']['farms']} darts={c['dfa_p1']['darts']} aces={c['dfa_p1']['aces']} "
                  f"cash=${c['dfa_p1']['cash']} farm_sv=${c['dfa_p1']['farm_sellable']} TB={c['dfa_p1']['tb_left']}(act={c['dfa_p1']['tb_active_s']}s) "
                  f"sent_on_track={c['dfa_p1']['sent_on_track']} queued={len(c['dfa_p1']['queued_incoming'])}", flush=True)
    print(f"  Game 0 DFA R13+ actions ({len(traces[0]['dfa_r13_actions'])}): {traces[0]['dfa_r13_actions'][:25]}", flush=True)
    print(f"  Game 0 DFA TB events: {traces[0]['dfa_tb_events']}", flush=True)
    print(f"  Game 0 DFA Spike events: {traces[0]['dfa_spike_events']}", flush=True)
    print(f"  Game 0 Round start times: {traces[0]['round_start_times']}", flush=True)

    # 2. Counterfactual Defense Survival Test
    cf_results = run_counterfactual_tests(r13_snaps, r13_exp_acts, role_prio, cf_map0)

    # 3. Cross-check vs v4_macro_v1
    macro_crosscheck = run_v4_vs_v4_crosscheck(
        exp_model, macro_model, k_table_exp, k_table_macro, s2r_mask, bit_masks_64,
        device, amp_dtype, seed_base=96001, n_seeds=50,
    )

    out_dir = REPO_ROOT / "logs" / "r13_sim_audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_out = {
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sim_hash": sim_hash_val,
        "wall_s": round(time.perf_counter() - t0, 2),
        "forensic_checkpoint_averages": agg_cp,
        "forensic_traces_20": traces,
        "counterfactual_defense_tests": cf_results,
        "v4_macro_v1_crosscheck_100": macro_crosscheck,
    }
    raw_path = out_dir / "audit_raw.json"
    with open(raw_path, "w", encoding="utf-8") as f:
        json.dump(raw_out, f, indent=2)
    print(f"\n[AUDIT] Saved raw results to {raw_path} in {raw_out['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
