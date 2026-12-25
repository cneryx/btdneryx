"""
Phase 0.1 Probe — R18 Draw Forensics on cneryx/btdneryx @ 4454785.

Replays:
  - lam095_s301 vs v4_macro_v1
  - lam099_s302 vs v4_macro_v1
at native T=1.0/stoch, sim2real=True, stateless per-env RNG, mirrored seats (seeds 97001..97050 x 2 = 100 games/matchup),
collecting >= 50 draws (>= 25 per matchup) and logging BEFORE auto-reset on every draw:
  - Per-seat sends (full game & R18+ Moab / FastCooldownCeramic counts and step/tick timestamps)
  - Per-seat lives trajectory in the final 10 steps + exact tick-by-tick replay of the final 6-tick step
  - Exact fatal leak bloon(s) per seat (type, original_kind, is_sent vs AI, id, spawn_round, camo, regrow, boosted, dist/frac)
  - Terminal round & exact terminal tick / time_s
  - Unspent TowerBoosts, BloonBoosts, Spikes, cash, and towers per seat
  - Mirrored +/-1-step timing comparison between P0 and P1 (send timing deltas, mirrored seed pair outcomes,
    and direct +/-1-step perturbation test on draw snapshots)

Outputs:
  - logs/phase0_probes/r18_draws.jsonl
  - logs/phase0_probes/r18_draws_report.json
  - logs/phase0_probes/r18_draws_report.md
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
    OBS_GLOBAL_DIM,
    SPATIAL_NUM_TYPES,
    V4_OBS_DIM,
    V4_P1_COMPACT_DIM,
    SpatialDFAGruPolicy,
    _make_bit_masks_64,
    _make_v4_swap_cols,
    reconstruct_v4_p1_from_compact,
    apply_sim2real_obs_mask,
    build_sim2real_obs_mask,
    load_spatial_model,
)
from scripts.eval_decoding_ablation import _act_spatial_stateless
from scripts.eval_step0_calibration import (
    HEAD_P0_COARSE,
    HEAD_P0_FINE,
    HEAD_P0_TYPE,
    HEAD_P1_COARSE,
    HEAD_P1_FINE,
    HEAD_P1_TYPE,
)
from scripts.eval_teacher_transfer import (
    EXPECTED_SIM_HASH,
    V4_ACTION_NAMES,
    git_short_rev,
    sha256_file,
)

DATA_DIR = "data"
MAP_PATH = "data/maps/offside.toml"
OUT_DIR = REPO_ROOT / "logs" / "phase0_probes"
FRAME_SKIP = 6
MAX_TICKS = 20000
SEED_BASE = 97001
N_SEEDS = 50  # 50 seeds x 2 seats = 100 games per matchup -> ~60-70 draws per matchup (>120 total)

MATCHUPS = [
    ("lam095_s301_vs_v4_macro_v1", "lam095_s301", Path("checkpoints_step2a/lam095_s301/spatial_latest.pt")),
    ("lam099_s302_vs_v4_macro_v1", "lam099_s302", Path("checkpoints_step2a/lam099_s302/spatial_latest.pt")),
]
MACRO_CKPT = Path("checkpoints_macro_v1/v4_macro_v1/spatial_latest.pt")

IDX_TB = V4_ACTION_NAMES.index("TowerBoost")
IDX_BB = V4_ACTION_NAMES.index("BloonBoost")
IDX_SEND_FCCERAM = V4_ACTION_NAMES.index("SendFastCooldownCeramic")
IDX_SEND_MOAB = V4_ACTION_NAMES.index("SendMoab")
SEND_INDICES = {i for i, n in enumerate(V4_ACTION_NAMES) if n.startswith("Send")}

# Approximate RBE per bloon kind for leak attribution
BLOON_RBE: Dict[str, int] = {
    "Red": 1,
    "Blue": 2,
    "Green": 3,
    "Yellow": 4,
    "Pink": 5,
    "Black": 11,
    "White": 11,
    "Lead": 23,
    "Zebra": 23,
    "Rainbow": 47,
    "Ceramic": 104,
    "Moab": 616,
    "Bfb": 3164,
    "Zomg": 16656,
}


def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _compute_offside_path_len(toml_path: Path) -> Tuple[float, float]:
    """Computes exact Euclidean path lengths for ai_path and sent_path from offside.toml."""
    import re
    text = toml_path.read_text(encoding="utf-8")

    def _parse_poly(key: str) -> float:
        m = re.search(rf"^{key}\s*=\s*\[(.*?)\n\]", text, re.MULTILINE | re.DOTALL)
        assert m is not None, f"Could not find {key} in {toml_path}"
        pts = re.findall(r"\[\s*([0-9.+-]+)\s*,\s*([0-9.+-]+)\s*\]", m.group(1))
        coords = [(float(x), float(y)) for x, y in pts]
        return sum(math.hypot(coords[i + 1][0] - coords[i][0], coords[i + 1][1] - coords[i][1]) for i in range(len(coords) - 1))

    return _parse_poly("ai_path"), _parse_poly("sent_path")


def parse_snapshot_json(raw_bytes: bytes) -> Dict[str, Any]:
    assert raw_bytes[:9] == b"BTDBSNAP\x01", f"Bad snapshot magic: {raw_bytes[:9]!r}"
    slug_len = struct.unpack_from("<I", raw_bytes, 9 + 4 + 4 + 4 + 8)[0]
    json_off = 9 + 4 + 4 + 4 + 8 + 4 + slug_len
    return json.loads(raw_bytes[json_off:].decode("utf-8"))


def _summarize_towers(p: Dict[str, Any]) -> Dict[str, Dict[str, int]]:
    out: Dict[str, Dict[str, int]] = {"Dart": {}, "Farm": {}, "Ace": {}}
    kmap = {"DartMonkey": "Dart", "BananaFarm": "Farm", "MonkeyAce": "Ace"}
    for t in p["towers"]:
        lbl = kmap.get(t["kind"], t["kind"])
        out.setdefault(lbl, {})
        tier = f"{t['path1']}-{t['path2']}"
        out[lbl][tier] = out[lbl].get(tier, 0) + 1
    return {k: dict(sorted(v.items())) for k, v in out.items() if v}


def _extract_near_exit_bloons(p: Dict[str, Any], ai_len: float, sent_len: float, top_k: int = 8) -> List[Dict[str, Any]]:
    rows = []
    for b in p["bloons"]:
        plen = sent_len if b["is_sent"] else ai_len
        dist = float(b["dist"])
        frac = dist / max(plen, 1.0)
        rem_px = plen - dist
        rows.append({
            "id": int(b["id"]),
            "kind": str(b["kind"]),
            "original_kind": str(b["original_kind"]),
            "is_sent": bool(b["is_sent"]),
            "source": "Sent" if b["is_sent"] else "AI",
            "spawn_round": int(b["spawn_round"]),
            "hp": int(b["hp"]),
            "camo": bool(b["camo"]),
            "regrow": bool(b["regrow"]),
            "boosted": bool(b["boosted"]),
            "dist": round(dist, 2),
            "rem_px": round(rem_px, 2),
            "frac": round(frac, 4),
            "rbe_est": BLOON_RBE.get(str(b["kind"]), int(b["hp"])),
        })
    rows.sort(key=lambda x: x["rem_px"])
    return rows[:top_k]


def _replay_final_step_tick_by_tick(
    snap_before: bytes,
    a0: Tuple[int, int, int],
    a1: Tuple[int, int, int],
    tick_env: btdb_env.VecOffsideEnv,
    ai_len: float,
    sent_len: float,
) -> Dict[str, Any]:
    """
    Replays the exact final 6-tick step tick-by-tick (frame_skip=1) from `snap_before`
    so we capture the EXACT tick k-1 pre-death state before auto-reset and exact terminal tick k.
    """
    tick_env.restore_env_bytes(0, snap_before)
    obs0 = np.empty((1, V4_OBS_DIM), dtype=np.uint16)
    tm0 = np.empty((1, SPATIAL_NUM_TYPES), dtype=np.bool_)
    obs1_c = np.empty((1, V4_P1_COMPACT_DIM), dtype=np.uint16)
    tm1 = np.empty((1, SPATIAL_NUM_TYPES), dtype=np.bool_)
    mids = np.empty((1,), dtype=np.int64)
    rew = np.empty((1,), dtype=np.float32)
    done = np.empty((1,), dtype=np.float32)
    rnd = np.empty((1,), dtype=np.int32)
    win = np.empty((1,), dtype=np.int32)

    tick_traj: List[Dict[str, Any]] = []
    last_pre_death_snap = snap_before
    st_init = parse_snapshot_json(snap_before)
    tick_traj.append({
        "subtick": -1,
        "tick": int(st_init["tick"]),
        "round": int(st_init["round"]),
        "time_s": round(float(st_init["time_s"]), 3),
        "p0_lives": int(st_init["players"][0]["lives"]),
        "p1_lives": int(st_init["players"][1]["lives"]),
    })

    term_subtick = -1
    term_tick = int(st_init["tick"])
    term_round = int(st_init["round"])
    term_win = 0
    done_hit = False

    for sub in range(FRAME_SKIP):
        last_pre_death_snap = bytes(tick_env.snapshot_env_bytes(0))
        st_pre = parse_snapshot_json(last_pre_death_snap)
        if sub == 0:
            at0, ac0, af0 = np.array([a0[0]], np.int64), np.array([a0[1]], np.int64), np.array([a0[2]], np.int64)
            at1, ac1, af1 = np.array([a1[0]], np.int64), np.array([a1[1]], np.int64), np.array([a1[2]], np.int64)
        else:
            z = np.zeros((1,), np.int64)
            at0 = ac0 = af0 = at1 = ac1 = af1 = z

        tick_env.step_spatial_into_bf16(
            at0, ac0, af0, at1, ac1, af1,
            obs0, tm0, None, rew, done, rnd, win,
            obs_p1=obs1_c, type_mask_p1=tm1, map_ids=mids,
        )
        if done[0] > 0.5:
            done_hit = True
            term_subtick = sub
            term_tick = int(st_pre["tick"]) + 1
            term_round = int(rnd[0])
            term_win = int(win[0])
            tick_traj.append({
                "subtick": sub,
                "tick": term_tick,
                "round": term_round,
                "time_s": round(float(st_pre["time_s"]) + 0.05, 3),
                "p0_lives": 0 if term_win in (0, -1) else None,
                "p1_lives": 0 if term_win in (0, 1) else None,
                "done": True,
                "winner": term_win,
            })
            break
        else:
            st_now = parse_snapshot_json(bytes(tick_env.snapshot_env_bytes(0)))
            tick_traj.append({
                "subtick": sub,
                "tick": int(st_now["tick"]),
                "round": int(st_now["round"]),
                "time_s": round(float(st_now["time_s"]), 3),
                "p0_lives": int(st_now["players"][0]["lives"]),
                "p1_lives": int(st_now["players"][1]["lives"]),
            })

    st_pre_death = parse_snapshot_json(last_pre_death_snap)
    p0 = st_pre_death["players"][0]
    p1 = st_pre_death["players"][1]

    # Identify fatal leak candidates: bloons closest to exit right before the fatal tick!
    # At tick dt=0.05s, even a boosted Pink/Ceramic/MOAB moves <= ~25 px/tick on Offside (RBS=14.32, path~2477px -> 173 px/s * 3.5x = ~605 px/s = ~30 px/tick).
    # We record top-5 closest bloons AND tag those within 45px of exit as fatal_leakers.
    p0_near = _extract_near_exit_bloons(p0, ai_len, sent_len, top_k=6)
    p1_near = _extract_near_exit_bloons(p1, ai_len, sent_len, top_k=6)

    def _pick_fatal(near: List[Dict[str, Any]], lives_pre: int) -> List[Dict[str, Any]]:
        if not near:
            return []
        leakers = [b for b in near if b["rem_px"] <= 45.0]
        if not leakers:
            leakers = [near[0]]
        return leakers

    p0_fatal = _pick_fatal(p0_near, int(p0["lives"]))
    p1_fatal = _pick_fatal(p1_near, int(p1["lives"]))

    if term_tick >= MAX_TICKS:
        cause = "max_ticks"
    elif term_round > 40:
        cause = "max_round"
    elif done_hit and term_win == 0:
        cause = "same_tick_double_ko"
    else:
        cause = f"other(done={done_hit},win={term_win})"

    return {
        "done_verified": done_hit,
        "draw_cause": cause,
        "terminal_subtick": term_subtick,
        "terminal_tick": term_tick,
        "terminal_round": term_round,
        "terminal_time_s": round(float(st_pre_death["time_s"]) + 0.05, 3),
        "tick_by_tick": tick_traj,
        "pre_death_tick": int(st_pre_death["tick"]),
        "pre_death_round": int(st_pre_death["round"]),
        "p0_pre_death": {
            "lives": int(p0["lives"]),
            "cash": round(float(p0["cash"]), 1),
            "eco": round(float(p0["eco"]), 1),
            "tb_left": int(p0["tower_boosts_left"]),
            "tb_active_s": round(float(p0["tower_boost_active_s"]), 2),
            "tb_cd_s": round(float(p0["tower_boost_cooldown_s"]), 2),
            "bb_left": int(p0["bloon_boosts_left"]),
            "bb_active_s": round(float(p0["bloon_boost_active_s"]), 2),
            "spikes_left": int(p0["spikes_left"]),
            "towers": _summarize_towers(p0),
            "fatal_leaks": p0_fatal,
            "near_exit_top6": p0_near,
            "queued_incoming_count": len(p0.get("incoming_sends", [])),
        },
        "p1_pre_death": {
            "lives": int(p1["lives"]),
            "cash": round(float(p1["cash"]), 1),
            "eco": round(float(p1["eco"]), 1),
            "tb_left": int(p1["tower_boosts_left"]),
            "tb_active_s": round(float(p1["tower_boost_active_s"]), 2),
            "tb_cd_s": round(float(p1["tower_boost_cooldown_s"]), 2),
            "bb_left": int(p1["bloon_boosts_left"]),
            "bb_active_s": round(float(p1["bloon_boost_active_s"]), 2),
            "spikes_left": int(p1["spikes_left"]),
            "towers": _summarize_towers(p1),
            "fatal_leaks": p1_fatal,
            "near_exit_top6": p1_near,
            "queued_incoming_count": len(p1.get("incoming_sends", [])),
        },
    }


def _perturb_timing_test(
    snap_r18: bytes,
    actions_from_r18: List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]],
    perturb_env: btdb_env.VecOffsideEnv,
) -> Dict[str, str]:
    """
    Tests +/-1-step timing sensitivity from R18 start (open-loop replay of recorded actions):
      - baseline: exact recorded actions
      - p0_delay_1step: shift P0's action stream by +1 step (insert 1 Noop at R18 start)
      - p1_delay_1step: shift P1's action stream by +1 step (insert 1 Noop at R18 start)
    """
    obs0 = np.empty((1, V4_OBS_DIM), dtype=np.uint16)
    tm0 = np.empty((1, SPATIAL_NUM_TYPES), dtype=np.bool_)
    obs1_c = np.empty((1, V4_P1_COMPACT_DIM), dtype=np.uint16)
    tm1 = np.empty((1, SPATIAL_NUM_TYPES), dtype=np.bool_)
    mids = np.empty((1,), dtype=np.int64)
    rew = np.empty((1,), dtype=np.float32)
    done = np.empty((1,), dtype=np.float32)
    rnd = np.empty((1,), dtype=np.int32)
    win = np.empty((1,), dtype=np.int32)

    noop = (0, 0, 0)
    variants = {
        "exact_replay": (0, 0),
        "p0_delayed_1step": (1, 0),
        "p1_delayed_1step": (0, 1),
    }
    res: Dict[str, str] = {}
    n_act = len(actions_from_r18)
    for name, (d0, d1) in variants.items():
        perturb_env.restore_env_bytes(0, snap_r18)
        outcome = "UNFINISHED"
        for k in range(n_act + 15):
            idx0 = k - d0
            idx1 = k - d1
            a0 = actions_from_r18[idx0][0] if 0 <= idx0 < n_act else noop
            a1 = actions_from_r18[idx1][1] if 0 <= idx1 < n_act else noop
            perturb_env.step_spatial_into_bf16(
                np.array([a0[0]], np.int64), np.array([a0[1]], np.int64), np.array([a0[2]], np.int64),
                np.array([a1[0]], np.int64), np.array([a1[1]], np.int64), np.array([a1[2]], np.int64),
                obs0, tm0, None, rew, done, rnd, win,
                obs_p1=obs1_c, type_mask_p1=tm1, map_ids=mids,
            )
            if done[0] > 0.5:
                w = int(win[0])
                outcome = f"P0_WIN@R{int(rnd[0])}" if w > 0 else (f"P1_WIN@R{int(rnd[0])}" if w < 0 else f"DRAW@R{int(rnd[0])}")
                break
        res[name] = outcome
    return res


@torch.no_grad()
def run_matchup_probe(
    matchup_key: str,
    cand_name: str,
    m_cand: SpatialDFAGruPolicy,
    k_cand: torch.Tensor,
    m_macro: SpatialDFAGruPolicy,
    k_macro: torch.Tensor,
    ctx: Dict[str, Any],
    ai_len: float,
    sent_len: float,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    device = ctx["device"]
    amp_dtype = ctx["amp_dtype"]
    s2r_mask = ctx["s2r_mask"]
    bit_masks_64 = ctx["bit_masks_64"]
    swap_cols = ctx["swap_cols"]
    tick_env = ctx["tick_env"]
    perturb_env = ctx["perturb_env"]

    B = N_SEEDS
    env = btdb_env.VecOffsideEnv(
        DATA_DIR, B, FRAME_SKIP, MAX_TICKS, 0, 0.0, False, [MAP_PATH], 0, True, False,
        int(SEED_BASE) & 0xFFFFFFFFFFFFFFFF,
    )

    all_games: List[Dict[str, Any]] = []
    all_draws: List[Dict[str, Any]] = []

    for seat in (0, 1):
        # seat=0: P0=cand, P1=v4_macro_v1; seat=1: P0=v4_macro_v1, P1=cand
        m_p0, k_p0, name_p0 = (m_cand, k_cand, cand_name) if seat == 0 else (m_macro, k_macro, "v4_macro_v1")
        m_p1, k_p1, name_p1 = (m_macro, k_macro, "v4_macro_v1") if seat == 0 else (m_cand, k_cand, cand_name)

        env.set_seed(int(SEED_BASE) & 0xFFFFFFFFFFFFFFFF)
        obs0 = np.empty((B, V4_OBS_DIM), dtype=np.uint16)
        tm0 = np.empty((B, SPATIAL_NUM_TYPES), dtype=np.bool_)
        obs1_c = np.empty((B, V4_P1_COMPACT_DIM), dtype=np.uint16)
        tm1 = np.empty((B, SPATIAL_NUM_TYPES), dtype=np.bool_)
        mids = np.empty((B,), dtype=np.int64)
        rew = np.empty((B,), dtype=np.float32)
        done = np.empty((B,), dtype=np.float32)
        rnd = np.empty((B,), dtype=np.int32)
        win = np.empty((B,), dtype=np.int32)

        env.reset_spatial_into_bf16(obs0, tm0, None, obs_p1=obs1_c, type_mask_p1=tm1, map_ids=mids)

        h0 = m_p0.init_hidden(B, device, dtype=amp_dtype)
        h1 = m_p1.init_hidden(B, device, dtype=amp_dtype)
        o1_full = torch.empty((B, V4_OBS_DIM), dtype=amp_dtype, device=device)
        seeds_i64 = torch.arange(SEED_BASE, SEED_BASE + B, dtype=torch.int64, device=device)
        arange_cache: Dict[Tuple[torch.device, int], torch.Tensor] = {}

        finished = np.zeros(B, dtype=bool)
        # Per-env rolling history (last 12 steps) + send logs + pre-step snapshots + R18 start snapshots
        lives_ring: List[collections.deque] = [collections.deque(maxlen=12) for _ in range(B)]
        p0_send_counts: List[collections.Counter] = [collections.Counter() for _ in range(B)]
        p1_send_counts: List[collections.Counter] = [collections.Counter() for _ in range(B)]
        p0_r18_sends: List[List[Dict[str, Any]]] = [[] for _ in range(B)]
        p1_r18_sends: List[List[Dict[str, Any]]] = [[] for _ in range(B)]
        p0_tb_steps: List[List[int]] = [[] for _ in range(B)]
        p1_tb_steps: List[List[int]] = [[] for _ in range(B)]
        p0_bb_steps: List[List[int]] = [[] for _ in range(B)]
        p1_bb_steps: List[List[int]] = [[] for _ in range(B)]
        r18_start_snap: List[Optional[bytes]] = [None] * B
        r18_actions: List[List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]]] = [[] for _ in range(B)]
        prev_snap: List[Optional[bytes]] = [None] * B

        max_steps = (MAX_TICKS // FRAME_SKIP) + 16
        for step in range(max_steps):
            if finished.all():
                break

            # Capture pre-step summary & snapshot (for active envs at R>=14 or low lives) BEFORE stepping
            cur_rounds = np.zeros(B, dtype=np.int32)
            cur_ticks = np.zeros(B, dtype=np.int32)
            for i in range(B):
                if finished[i]:
                    continue
                s = env.get_env_summary(i)
                r_i = int(s["round"])
                tk_i = int(s["tick"])
                cur_rounds[i] = r_i
                cur_ticks[i] = tk_i
                lv = s["lives"]
                lives_ring[i].append({
                    "step": step,
                    "tick": tk_i,
                    "round": r_i,
                    "p0_lives": int(lv[0]),
                    "p1_lives": int(lv[1]),
                })
                if r_i >= 15 or lv[0] <= 75 or lv[1] <= 75:
                    sb = bytes(env.snapshot_env_bytes(i))
                    prev_snap[i] = sb
                    if r_i >= 18 and r18_start_snap[i] is None:
                        r18_start_snap[i] = sb

            o0_raw = torch.from_numpy(obs0).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
            o1_g28 = torch.from_numpy(obs1_c).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
            reconstruct_v4_p1_from_compact(o0_raw, o1_g28, swap_cols, out=o1_full)

            o0_act = apply_sim2real_obs_mask(o0_raw, s2r_mask)
            o1_act = apply_sim2real_obs_mask(o1_full, s2r_mask)
            tm0_g = torch.from_numpy(tm0).to(device, non_blocking=True)
            tm1_g = torch.from_numpy(tm1).to(device, non_blocking=True)
            mi_g = torch.from_numpy(mids).to(device, non_blocking=True)

            at0, ac0, af0, h0 = _act_spatial_stateless(
                m_p0, env, 0, o0_act, tm0_g, mi_g, k_p0, h0,
                bit_masks_64, seeds_i64, step, HEAD_P0_TYPE, HEAD_P0_COARSE, HEAD_P0_FINE,
                1.0, 1.0, arange_cache,
            )
            at1, ac1, af1, h1 = _act_spatial_stateless(
                m_p1, env, 1, o1_act, tm1_g, mi_g, k_p1, h1,
                bit_masks_64, seeds_i64, step, HEAD_P1_TYPE, HEAD_P1_COARSE, HEAD_P1_FINE,
                1.0, 1.0, arange_cache,
            )

            for i in range(B):
                if finished[i]:
                    continue
                a0_t, a1_t = int(at0[i]), int(at1[i])
                r_i = int(cur_rounds[i])
                tk_i = int(cur_ticks[i])
                if a0_t in SEND_INDICES:
                    nm = V4_ACTION_NAMES[a0_t]
                    p0_send_counts[i][nm] += 1
                    if r_i >= 18:
                        p0_r18_sends[i].append({"step": step, "tick": tk_i, "round": r_i, "send": nm})
                elif a0_t == IDX_TB:
                    p0_tb_steps[i].append(step)
                elif a0_t == IDX_BB:
                    p0_bb_steps[i].append(step)

                if a1_t in SEND_INDICES:
                    nm = V4_ACTION_NAMES[a1_t]
                    p1_send_counts[i][nm] += 1
                    if r_i >= 18:
                        p1_r18_sends[i].append({"step": step, "tick": tk_i, "round": r_i, "send": nm})
                elif a1_t == IDX_TB:
                    p1_tb_steps[i].append(step)
                elif a1_t == IDX_BB:
                    p1_bb_steps[i].append(step)

                if r18_start_snap[i] is not None:
                    r18_actions[i].append(((a0_t, int(ac0[i]), int(af0[i])), (a1_t, int(ac1[i]), int(af1[i]))))

            env.step_spatial_into_bf16(
                at0, ac0, af0, at1, ac1, af1,
                obs0, tm0, None, rew, done, rnd, win,
                obs_p1=obs1_c, type_mask_p1=tm1, map_ids=mids,
            )

            d_new = (done > 0.5) & (~finished)
            if d_new.any():
                for i in np.flatnonzero(d_new):
                    w_p0 = int(win[i])
                    w_cand = w_p0 if seat == 0 else -w_p0
                    out_cand = "W" if w_cand > 0 else ("L" if w_cand < 0 else "D")
                    t_rnd = int(rnd[i])
                    game_rec = {
                        "matchup": matchup_key,
                        "cand": cand_name,
                        "opp": "v4_macro_v1",
                        "seed": int(SEED_BASE + i),
                        "seat": int(seat),
                        "p0": name_p0,
                        "p1": name_p1,
                        "outcome_cand": out_cand,
                        "score_cand": 1.0 if out_cand == "W" else (0.0 if out_cand == "L" else 0.5),
                        "terminal_round": t_rnd,
                        "terminal_step": int(step),
                    }
                    all_games.append(game_rec)

                    if w_p0 == 0:
                        assert prev_snap[i] is not None, f"Missing pre-step snapshot on draw seed={SEED_BASE+i} R{t_rnd}"
                        tick_info = _replay_final_step_tick_by_tick(
                            prev_snap[i],
                            (int(at0[i]), int(ac0[i]), int(af0[i])),
                            (int(at1[i]), int(ac1[i]), int(af1[i])),
                            tick_env,
                            ai_len,
                            sent_len,
                        )
                        perturb_res = (
                            _perturb_timing_test(r18_start_snap[i], r18_actions[i], perturb_env)
                            if r18_start_snap[i] is not None
                            else {}
                        )

                        def _first_send_step(sends: List[Dict[str, Any]], target: Optional[str] = None) -> Optional[int]:
                            for ev in sends:
                                if target is None or ev["send"] == target:
                                    return int(ev["step"])
                            return None

                        p0_first_r18 = _first_send_step(p0_r18_sends[i])
                        p1_first_r18 = _first_send_step(p1_r18_sends[i])
                        p0_first_moab = _first_send_step(p0_r18_sends[i], "SendMoab")
                        p1_first_moab = _first_send_step(p1_r18_sends[i], "SendMoab")
                        p0_first_fcc = _first_send_step(p0_r18_sends[i], "SendFastCooldownCeramic")
                        p1_first_fcc = _first_send_step(p1_r18_sends[i], "SendFastCooldownCeramic")

                        draw_rec = {
                            "matchup": matchup_key,
                            "cand": cand_name,
                            "opp": "v4_macro_v1",
                            "seed": int(SEED_BASE + i),
                            "seat": int(seat),
                            "p0_name": name_p0,
                            "p1_name": name_p1,
                            "terminal_step": int(step),
                            "terminal_round": tick_info["terminal_round"],
                            "terminal_tick": tick_info["terminal_tick"],
                            "terminal_time_s": tick_info["terminal_time_s"],
                            "terminal_subtick": tick_info["terminal_subtick"],
                            "draw_cause": tick_info["draw_cause"],
                            "lives_traj_last10_steps": list(lives_ring[i])[-10:],
                            "final_step_tick_by_tick": tick_info["tick_by_tick"],
                            "p0_sends_total": dict(p0_send_counts[i]),
                            "p1_sends_total": dict(p1_send_counts[i]),
                            "p0_r18_sends": p0_r18_sends[i],
                            "p1_r18_sends": p1_r18_sends[i],
                            "p0_r18_moab_count": sum(1 for e in p0_r18_sends[i] if e["send"] == "SendMoab"),
                            "p1_r18_moab_count": sum(1 for e in p1_r18_sends[i] if e["send"] == "SendMoab"),
                            "p0_r18_fcceram_count": sum(1 for e in p0_r18_sends[i] if e["send"] == "SendFastCooldownCeramic"),
                            "p1_r18_fcceram_count": sum(1 for e in p1_r18_sends[i] if e["send"] == "SendFastCooldownCeramic"),
                            "p0_first_r18_send_step": p0_first_r18,
                            "p1_first_r18_send_step": p1_first_r18,
                            "delta_first_r18_send_steps_p0_minus_p1": (
                                (p0_first_r18 - p1_first_r18)
                                if (p0_first_r18 is not None and p1_first_r18 is not None)
                                else None
                            ),
                            "p0_first_moab_step": p0_first_moab,
                            "p1_first_moab_step": p1_first_moab,
                            "delta_first_moab_steps_p0_minus_p1": (
                                (p0_first_moab - p1_first_moab)
                                if (p0_first_moab is not None and p1_first_moab is not None)
                                else None
                            ),
                            "p0_first_fcceram_step": p0_first_fcc,
                            "p1_first_fcceram_step": p1_first_fcc,
                            "delta_first_fcceram_steps_p0_minus_p1": (
                                (p0_first_fcc - p1_first_fcc)
                                if (p0_first_fcc is not None and p1_first_fcc is not None)
                                else None
                            ),
                            "p0_pre_death": tick_info["p0_pre_death"],
                            "p1_pre_death": tick_info["p1_pre_death"],
                            "timing_perturbation": perturb_res,
                        }
                        all_draws.append(draw_rec)

                    finished[i] = True
                dg = torch.from_numpy(d_new).to(device)
                h0[:, dg, :] = 0.0
                h1[:, dg, :] = 0.0

        assert finished.all(), f"Not all games finished for {matchup_key} seat={seat}"

    return all_games, all_draws


def _summarize_draws(games: List[Dict[str, Any]], draws: List[Dict[str, Any]]) -> Dict[str, Any]:
    def _group_stats(g_list: List[Dict[str, Any]], d_list: List[Dict[str, Any]]) -> Dict[str, Any]:
        n = len(g_list)
        w = sum(1 for g in g_list if g["outcome_cand"] == "W")
        d = sum(1 for g in g_list if g["outcome_cand"] == "D")
        l = sum(1 for g in g_list if g["outcome_cand"] == "L")
        score_pct = round(100.0 * (w + 0.5 * d) / max(n, 1), 2)

        nd = len(d_list)
        rnd_hist = dict(sorted(collections.Counter(x["terminal_round"] for x in d_list).items()))
        cause_hist = dict(collections.Counter(x["draw_cause"] for x in d_list))
        subtick_hist = dict(sorted(collections.Counter(x["terminal_subtick"] for x in d_list).items()))

        # Fatal leak attribution across both seats (2*nd seat deaths)
        fatal_src_pair = collections.Counter()
        fatal_kind_p0 = collections.Counter()
        fatal_kind_p1 = collections.Counter()
        fatal_source_seats = collections.Counter()
        fatal_kind_source_seats = collections.Counter()
        fatal_spawn_rnds = collections.Counter()

        # Unspent TB stats
        any_unspent_tb = 0
        both_unspent_tb = 0
        p0_tb_hist = collections.Counter()
        p1_tb_hist = collections.Counter()
        tb_active_p0 = 0
        tb_active_p1 = 0
        tb_cd_p0 = 0
        tb_cd_p1 = 0

        # R18 sends stats
        both_sent_moab = 0
        both_sent_fcc = 0
        either_sent_moab = 0
        either_sent_fcc = 0
        both_sent_r18_any = 0
        r18_moab_p0_sum = 0
        r18_moab_p1_sum = 0
        r18_fcc_p0_sum = 0
        r18_fcc_p1_sum = 0

        # Timing deltas
        delta_first_r18 = collections.Counter()
        delta_first_moab = collections.Counter()
        delta_first_fcc = collections.Counter()

        # Perturbation outcomes
        pert_exact = collections.Counter()
        pert_p0_d1 = collections.Counter()
        pert_p1_d1 = collections.Counter()

        for x in d_list:
            p0d = x["p0_pre_death"]
            p1d = x["p1_pre_death"]

            f0 = p0d["fatal_leaks"]
            f1 = p1d["fatal_leaks"]
            s0 = f0[0]["source"] if f0 else "None"
            s1 = f1[0]["source"] if f1 else "None"
            k0 = f"{f0[0]['source']}:{f0[0]['kind']}" if f0 else "None"
            k1 = f"{f1[0]['source']}:{f1[0]['kind']}" if f1 else "None"
            fatal_src_pair[f"P0={s0} | P1={s1}"] += 1
            fatal_kind_p0[k0] += 1
            fatal_kind_p1[k1] += 1
            fatal_source_seats[s0] += 1
            fatal_source_seats[s1] += 1
            fatal_kind_source_seats[k0] += 1
            fatal_kind_source_seats[k1] += 1
            if f0:
                fatal_spawn_rnds[f"R{f0[0]['spawn_round']}({s0})"] += 1
            if f1:
                fatal_spawn_rnds[f"R{f1[0]['spawn_round']}({s1})"] += 1

            tb0 = int(p0d["tb_left"])
            tb1 = int(p1d["tb_left"])
            p0_tb_hist[tb0] += 1
            p1_tb_hist[tb1] += 1
            if tb0 > 0 or tb1 > 0:
                any_unspent_tb += 1
            if tb0 > 0 and tb1 > 0:
                both_unspent_tb += 1
            if p0d["tb_active_s"] > 0:
                tb_active_p0 += 1
            if p1d["tb_active_s"] > 0:
                tb_active_p1 += 1
            if p0d["tb_cd_s"] > 0 and p0d["tb_active_s"] <= 0:
                tb_cd_p0 += 1
            if p1d["tb_cd_s"] > 0 and p1d["tb_active_s"] <= 0:
                tb_cd_p1 += 1

            m0, m1 = x["p0_r18_moab_count"], x["p1_r18_moab_count"]
            c0, c1 = x["p0_r18_fcceram_count"], x["p1_r18_fcceram_count"]
            r18_moab_p0_sum += m0
            r18_moab_p1_sum += m1
            r18_fcc_p0_sum += c0
            r18_fcc_p1_sum += c1
            if m0 > 0 and m1 > 0:
                both_sent_moab += 1
            if m0 > 0 or m1 > 0:
                either_sent_moab += 1
            if c0 > 0 and c1 > 0:
                both_sent_fcc += 1
            if c0 > 0 or c1 > 0:
                either_sent_fcc += 1
            if len(x["p0_r18_sends"]) > 0 and len(x["p1_r18_sends"]) > 0:
                both_sent_r18_any += 1

            if x["delta_first_r18_send_steps_p0_minus_p1"] is not None:
                delta_first_r18[int(x["delta_first_r18_send_steps_p0_minus_p1"])] += 1
            if x["delta_first_moab_steps_p0_minus_p1"] is not None:
                delta_first_moab[int(x["delta_first_moab_steps_p0_minus_p1"])] += 1
            if x["delta_first_fcceram_steps_p0_minus_p1"] is not None:
                delta_first_fcc[int(x["delta_first_fcceram_steps_p0_minus_p1"])] += 1

            pt = x.get("timing_perturbation", {})
            if pt:
                pert_exact[pt.get("exact_replay", "NONE").split("@")[0]] += 1
                pert_p0_d1[pt.get("p0_delayed_1step", "NONE").split("@")[0]] += 1
                pert_p1_d1[pt.get("p1_delayed_1step", "NONE").split("@")[0]] += 1

        # Mirrored seed pair analysis (same (matchup, seed), seat=0 vs seat=1)
        by_seed: Dict[Tuple[str, int], Dict[int, Dict[str, Any]]] = {}
        for g in g_list:
            by_seed.setdefault((str(g["matchup"]), int(g["seed"])), {})[int(g["seat"])] = g
        pair_outcomes = collections.Counter()
        draw_by_seed: Dict[Tuple[str, int], Dict[int, Dict[str, Any]]] = {}
        for x in d_list:
            draw_by_seed.setdefault((str(x["matchup"]), int(x["seed"])), {})[int(x["seat"])] = x
        both_draw_tick_diffs: List[int] = []
        for s_key, sd in by_seed.items():
            if 0 in sd and 1 in sd:
                pair_outcomes[f"s0={sd[0]['outcome_cand']},s1={sd[1]['outcome_cand']}"] += 1
                if s_key in draw_by_seed and 0 in draw_by_seed[s_key] and 1 in draw_by_seed[s_key]:
                    both_draw_tick_diffs.append(
                        abs(draw_by_seed[s_key][0]["terminal_tick"] - draw_by_seed[s_key][1]["terminal_tick"])
                    )

        return {
            "n_games": n,
            "wdl_cand": f"{w}-{d}-{l}",
            "score_cand_pct": score_pct,
            "n_draws": nd,
            "draw_rate_pct": round(100.0 * nd / max(n, 1), 2),
            "terminal_round_hist": {str(k): v for k, v in rnd_hist.items()},
            "draw_cause_hist": dict(cause_hist),
            "terminal_subtick_hist": {str(k): v for k, v in subtick_hist.items()},
            "terminal_tick_min_med_max": [
                int(min(x["terminal_tick"] for x in d_list)),
                round(float(np.median([x["terminal_tick"] for x in d_list])), 1),
                int(max(x["terminal_tick"] for x in d_list)),
            ] if d_list else [],
            "fatal_leak_source_pair_hist": dict(fatal_src_pair.most_common()),
            "fatal_leak_source_seat_totals": dict(fatal_source_seats.most_common()),
            "fatal_leak_kind_source_seat_totals": dict(fatal_kind_source_seats.most_common()),
            "fatal_leak_spawn_round_seat_totals": dict(fatal_spawn_rnds.most_common()),
            "unspent_tb_any_seat_count": any_unspent_tb,
            "unspent_tb_any_seat_pct": round(100.0 * any_unspent_tb / max(nd, 1), 2),
            "unspent_tb_both_seats_count": both_unspent_tb,
            "unspent_tb_both_seats_pct": round(100.0 * both_unspent_tb / max(nd, 1), 2),
            "p0_tb_left_hist": {str(k): v for k, v in sorted(p0_tb_hist.items())},
            "p1_tb_left_hist": {str(k): v for k, v in sorted(p1_tb_hist.items())},
            "tb_active_at_death_p0_p1": [tb_active_p0, tb_active_p1],
            "tb_on_cooldown_at_death_p0_p1": [tb_cd_p0, tb_cd_p1],
            "r18_sends_summary": {
                "both_sent_r18_any": both_sent_r18_any,
                "both_sent_moab": both_sent_moab,
                "either_sent_moab": either_sent_moab,
                "both_sent_fcceram": both_sent_fcc,
                "either_sent_fcceram": either_sent_fcc,
                "avg_r18_moab_p0": round(r18_moab_p0_sum / max(nd, 1), 2),
                "avg_r18_moab_p1": round(r18_moab_p1_sum / max(nd, 1), 2),
                "avg_r18_fcceram_p0": round(r18_fcc_p0_sum / max(nd, 1), 2),
                "avg_r18_fcceram_p1": round(r18_fcc_p1_sum / max(nd, 1), 2),
            },
            "delta_first_r18_send_steps_p0_minus_p1": {str(k): v for k, v in sorted(delta_first_r18.items())},
            "delta_first_moab_steps_p0_minus_p1": {str(k): v for k, v in sorted(delta_first_moab.items())},
            "delta_first_fcceram_steps_p0_minus_p1": {str(k): v for k, v in sorted(delta_first_fcc.items())},
            "timing_perturbation_from_r18_start": {
                "exact_replay": dict(pert_exact),
                "p0_delayed_1step": dict(pert_p0_d1),
                "p1_delayed_1step": dict(pert_p1_d1),
            },
            "mirrored_seed_pair_outcomes": dict(pair_outcomes.most_common()),
            "mirrored_both_draw_n": len(both_draw_tick_diffs),
            "mirrored_both_draw_abs_tick_diff_med": (
                round(float(np.median(both_draw_tick_diffs)), 1) if both_draw_tick_diffs else None
            ),
        }

    out: Dict[str, Any] = {"pooled": _group_stats(games, draws), "by_matchup": {}}
    for mk, _, _ in MATCHUPS:
        g_sub = [g for g in games if g["matchup"] == mk]
        d_sub = [d for d in draws if d["matchup"] == mk]
        out["by_matchup"][mk] = _group_stats(g_sub, d_sub)
    return out


def _render_report_md(report: Dict[str, Any], sample_draws: List[Dict[str, Any]]) -> str:
    p = report["summary"]["pooled"]
    lines = [
        "# Phase 0.1 Probe — R18 Draw Forensics",
        "",
        f"- **Timestamp (UTC):** `{report['provenance']['timestamp_utc']}`",
        f"- **Git Rev:** `{report['provenance']['git_rev']}`",
        f"- **Verified `sim_hash`:** `{report['provenance']['sim_hash']}`",
        f"- **Protocol:** Native `T=1.0/stoch`, `sim2real=True`, stateless per-env RNG, mirrored seeds `{SEED_BASE}..{SEED_BASE + N_SEEDS - 1}` x 2 seats (`{N_SEEDS * 2}` games/matchup), pre-auto-reset tick-by-tick capture on every draw.",
        f"- **Per-draw JSONL:** `logs/phase0_probes/r18_draws.jsonl` (`{p['n_draws']}` draws logged)",
        "",
        "## 1. Headline Matchup & Draw Summary",
        "",
        "| Matchup | W-D-L (Cand) | Score `(W+0.5D)/N` | Draws | Draw Rate | Draw Rounds | Draw Causes |",
        "| :--- | :---: | ---: | ---: | ---: | :--- | :--- |",
    ]
    for mk, _, _ in MATCHUPS:
        m = report["summary"]["by_matchup"][mk]
        lines.append(
            f"| `{mk}` | `{m['wdl_cand']}` | **{m['score_cand_pct']:.2f}%** | `{m['n_draws']}` | "
            f"{m['draw_rate_pct']:.1f}% | `{m['terminal_round_hist']}` | `{m['draw_cause_hist']}` |"
        )
    lines.append(
        f"| **Pooled** | `{p['wdl_cand']}` | **{p['score_cand_pct']:.2f}%** | **`{p['n_draws']}`** | "
        f"**{p['draw_rate_pct']:.1f}%** | `{p['terminal_round_hist']}` | `{p['draw_cause_hist']}` |"
    )

    lines += [
        "",
        "## 2. Fatal Leak Attribution (Exact Tick `k-1` Pre-Death State Before Auto-Reset)",
        "",
        f"- **Fatal leak source pair (P0 vs P1):** `{p['fatal_leak_source_pair_hist']}`",
        f"- **Fatal leak source across all `{2 * p['n_draws']}` dying seats:** `{p['fatal_leak_source_seat_totals']}`",
        f"- **Fatal leak bloon `Source:Kind` across all dying seats:** `{p['fatal_leak_kind_source_seat_totals']}`",
        f"- **Fatal leak spawn round & source:** `{p['fatal_leak_spawn_round_seat_totals']}`",
        f"- **Terminal tick `[min, median, max]`:** `{p['terminal_tick_min_med_max']}` | **Sub-tick inside 6-tick step:** `{p['terminal_subtick_hist']}`",
        "",
        "## 3. R18 Sends (`Moab` / `FastCooldownCeramic`) & Unspent Tower Boosts",
        "",
        f"- **R18 sends (`Moab` / `FastCooldownCeramic`):** `{p['r18_sends_summary']}`",
        f"- **Unspent Tower Boosts (at least 1 seat had TB left):** `{p['unspent_tb_any_seat_count']}/{p['n_draws']}` (`{p['unspent_tb_any_seat_pct']:.1f}%`)",
        f"- **Unspent Tower Boosts (both seats had TB left):** `{p['unspent_tb_both_seats_count']}/{p['n_draws']}` (`{p['unspent_tb_both_seats_pct']:.1f}%`)",
        f"- **P0 TB left histogram:** `{p['p0_tb_left_hist']}` | **P1 TB left histogram:** `{p['p1_tb_left_hist']}`",
        f"- **TB active at death `[P0, P1]`:** `{p['tb_active_at_death_p0_p1']}` | **TB on cooldown at death `[P0, P1]`:** `{p['tb_on_cooldown_at_death_p0_p1']}`",
        "",
        "## 4. Mirrored & `+/-1-Step` Timing Sensitivity",
        "",
        f"- **`first_r18_send_step(P0) - first_r18_send_step(P1)`:** `{p['delta_first_r18_send_steps_p0_minus_p1']}`",
        f"- **`first_moab_step(P0) - first_moab_step(P1)`:** `{p['delta_first_moab_steps_p0_minus_p1']}`",
        f"- **`first_fcceram_step(P0) - first_fcceram_step(P1)`:** `{p['delta_first_fcceram_steps_p0_minus_p1']}`",
        f"- **Direct `+/-1-step` shift from R18 start (open-loop replay of recorded actions):**",
        f"  - Exact replay: `{p['timing_perturbation_from_r18_start']['exact_replay']}`",
        f"  - P0 delayed +1 step (`0.30s`): `{p['timing_perturbation_from_r18_start']['p0_delayed_1step']}`",
        f"  - P1 delayed +1 step (`0.30s`): `{p['timing_perturbation_from_r18_start']['p1_delayed_1step']}`",
        f"- **Mirrored seed pairs (`seat=0` vs `seat=1` on identical seeds):** `{p['mirrored_seed_pair_outcomes']}` (both-draw pairs=`{p['mirrored_both_draw_n']}`, median `|tick_s0 - tick_s1|`=`{p['mirrored_both_draw_abs_tick_diff_med']}`)",
        "",
        "## 5. Sample Draw Traces (First 3 Draws)",
        "",
    ]

    for idx, d in enumerate(sample_draws[:3], start=1):
        traj_str = " -> ".join(
            f"R{x['round']}@t{x['tick']}({x['p0_lives']}/{x['p1_lives']})"
            for x in d["lives_traj_last10_steps"][-6:]
        )
        tbt_str = " -> ".join(
            f"t{x['tick']}({x['p0_lives']}/{x['p1_lives']})"
            for x in d["final_step_tick_by_tick"]
        )
        f0 = [(b["source"], b["kind"], b["id"], b["spawn_round"], b["rem_px"]) for b in d["p0_pre_death"]["fatal_leaks"][:3]]
        f1 = [(b["source"], b["kind"], b["id"], b["spawn_round"], b["rem_px"]) for b in d["p1_pre_death"]["fatal_leaks"][:3]]
        lines += [
            f"### Sample {idx}: `{d['matchup']}` seed=`{d['seed']}` seat=`{d['seat']}` (`{d['p0_name']}` vs `{d['p1_name']}`)",
            f"- **Terminal:** `R{d['terminal_round']}` tick `{d['terminal_tick']}` (`t={d['terminal_time_s']}s`, cause=`{d['draw_cause']}`)",
            f"- **Lives (last 6 steps):** `{traj_str}`",
            f"- **Final 6-tick step tick-by-tick:** `{tbt_str}`",
            f"- **P0 pre-death:** lives=`{d['p0_pre_death']['lives']}`, cash=`${d['p0_pre_death']['cash']}`, TB_left=`{d['p0_pre_death']['tb_left']}` (act=`{d['p0_pre_death']['tb_active_s']}s`, cd=`{d['p0_pre_death']['tb_cd_s']}s`), R18 Moab=`{d['p0_r18_moab_count']}`, R18 FCCeram=`{d['p0_r18_fcceram_count']}`, fatal=`{f0}`",
            f"- **P1 pre-death:** lives=`{d['p1_pre_death']['lives']}`, cash=`${d['p1_pre_death']['cash']}`, TB_left=`{d['p1_pre_death']['tb_left']}` (act=`{d['p1_pre_death']['tb_active_s']}s`, cd=`{d['p1_pre_death']['tb_cd_s']}s`), R18 Moab=`{d['p1_r18_moab_count']}`, R18 FCCeram=`{d['p1_r18_fcceram_count']}`, fatal=`{f1}`",
            f"- **Timing perturbation:** `{d['timing_perturbation']}`",
            "",
        ]
    return "\n".join(lines) + "\n"


def main() -> int:
    t0 = time.perf_counter()
    sim_hash_val = str(btdb_env.sim_hash(DATA_DIR, [MAP_PATH]))
    if sim_hash_val != EXPECTED_SIM_HASH:
        raise RuntimeError(f"sim_hash mismatch: got {sim_hash_val}, expected {EXPECTED_SIM_HASH}")
    print(f"[PROBE 0.1] sim_hash VERIFIED = {sim_hash_val}", flush=True)

    ai_len, sent_len = _compute_offside_path_len(REPO_ROOT / MAP_PATH)
    print(f"[PROBE 0.1] Offside track lengths: ai_path={ai_len:.2f}px, sent_path={sent_len:.2f}px", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    probe_env = btdb_env.VecOffsideEnv(DATA_DIR, 1, FRAME_SKIP, MAX_TICKS, 0, 0.0, False, [MAP_PATH], 0, True, False, 1)
    sp_table = torch.from_numpy(probe_env.map_spatial_table()).to(device, dtype=amp_dtype)
    del probe_env

    tick_env = btdb_env.VecOffsideEnv(DATA_DIR, 1, 1, MAX_TICKS, 0, 0.0, False, [MAP_PATH], 0, True, False, 1)
    perturb_env = btdb_env.VecOffsideEnv(DATA_DIR, 1, FRAME_SKIP, MAX_TICKS, 0, 0.0, False, [MAP_PATH], 0, True, False, 1)

    ctx = {
        "device": device,
        "amp_dtype": amp_dtype,
        "s2r_mask": build_sim2real_obs_mask(V4_OBS_DIM, device, amp_dtype),
        "bit_masks_64": _make_bit_masks_64(device),
        "swap_cols": _make_v4_swap_cols(device),
        "tick_env": tick_env,
        "perturb_env": perturb_env,
    }

    def _load(p: Path) -> Tuple[SpatialDFAGruPolicy, torch.Tensor]:
        m, ck = load_spatial_model(str(p), device, expected_sim_hash=EXPECTED_SIM_HASH, allow_hash_mismatch=False)
        assert bool(ck.get("sim2real", False)), f"Expected sim2real=True in {p}"
        m = m.to(device, dtype=amp_dtype).eval()
        if device.type == "cuda":
            m.gru.flatten_parameters()
        with torch.no_grad():
            kt = m.encode_coarse_table(sp_table)
        return m, kt

    m_macro, k_macro = _load(MACRO_CKPT)

    all_games: List[Dict[str, Any]] = []
    all_draws: List[Dict[str, Any]] = []
    for mk, cname, cpath in MATCHUPS:
        tm = time.perf_counter()
        m_cand, k_cand = _load(cpath)
        games, draws = run_matchup_probe(mk, cname, m_cand, k_cand, m_macro, k_macro, ctx, ai_len, sent_len)
        all_games.extend(games)
        all_draws.extend(draws)
        w = sum(1 for g in games if g["outcome_cand"] == "W")
        d = sum(1 for g in games if g["outcome_cand"] == "D")
        l = sum(1 for g in games if g["outcome_cand"] == "L")
        print(
            f"[PROBE 0.1] {mk}: W-D-L={w}-{d}-{l} score={100.0*(w+0.5*d)/len(games):.2f}% "
            f"| draws_logged={len(draws)} ({time.perf_counter() - tm:.1f}s)",
            flush=True,
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jsonl_path = OUT_DIR / "r18_draws.jsonl"
    with open(jsonl_path, "w", encoding="utf-8") as fh:
        for rec in all_draws:
            fh.write(json.dumps(rec) + "\n")

    summary = _summarize_draws(all_games, all_draws)
    report = {
        "provenance": {
            "timestamp_utc": _utc_now(),
            "git_rev": git_short_rev(),
            "sim_hash": sim_hash_val,
            "seed_base": SEED_BASE,
            "n_seeds_per_matchup": N_SEEDS,
            "games_per_matchup": N_SEEDS * 2,
            "ai_path_len_px": round(ai_len, 2),
            "sent_path_len_px": round(sent_len, 2),
            "wall_s": round(time.perf_counter() - t0, 2),
            "checkpoints": {
                "v4_macro_v1": {"path": str(MACRO_CKPT), "sha256": sha256_file(str(MACRO_CKPT))},
                **{cname: {"path": str(cpath), "sha256": sha256_file(str(cpath))} for _, cname, cpath in MATCHUPS},
            },
        },
        "summary": summary,
    }
    json_path = OUT_DIR / "r18_draws_report.json"
    md_path = OUT_DIR / "r18_draws_report.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(_render_report_md(report, all_draws), encoding="utf-8")

    print(f"[PROBE 0.1] Done in {time.perf_counter() - t0:.1f}s -> {jsonl_path}, {json_path}, {md_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
