"""CPU-Only 66-Map `btdb_live` Release Verifier (`scripts/verify_btdb_live_release.py`, 5 Gates + Live-Obs/Mask Parity)."""
from __future__ import annotations

import os

# Strictly enforce CPU-only execution BEFORE importing torch or btdb_env
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["RAYON_NUM_THREADS"] = "4"

import argparse, datetime as _dt, json, re, subprocess, sys, time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np, torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from btdb_live.benchmark_readiness import (
    DEFAULT_OFFLINE_FRAME, benchmark_agent_across_maps, benchmark_cold_oracle_and_summary, verify_52_action_decoding_all_maps,
)
from btdb_live.config import (
    BLOON_NAMES,
    DATA_DIR,
    SendSpec,
    TRACK_BUCKETS,
    V5_NUM_PTR_TYPES,
    V5_NUM_TYPES,
    V5_OBS_DIM,
    V5_ORACLE_K,
    V5_PLACE_TYPES,
    V5_PTR_TYPE_START,
    load_specs,
)
from btdb_live.map_loader import LiveMapProfile, load_map_profile
from btdb_live.state_tracker import KIND_ACE, KIND_DART, KIND_FARM, LiveStateTracker, TrackedTower
from btdb_live.v5_adapter import (
    V5LiveAgent,
    apply_v5_sim2real_mask_np,
    build_v5_live_masks,
    build_v5_live_obs,
    sync_stable_tower_slots,
)
from btdb_live.vision import DetectedBloon, DetectedOppTower, map_has_same_paths
from rl.cand_map_summary import build_cand_map_summary
from rl.map_partitions import ALL_ACTIVE_MAPS
from rl.train_v5 import V5_ORACLE_K_DEFAULT, apply_sim2real_obs_mask, build_sim2real_obs_mask, load_v5_model, make_strategy_z_tensor
from scripts.build_fork_archive import load_fork_archive

DEFAULT_LATEGAME_FORK_ARCHIVE = REPO_ROOT / "data" / "fork_archives" / "multimap_long4_brf_gz_ready_train.btdbarch"


_BLOON_NAME_TO_IDX: Dict[str, int] = {name.lower(): idx for idx, name in enumerate(BLOON_NAMES)}
_TOWER_KIND_MAP: Dict[str, int] = {"DartMonkey": KIND_DART, "BananaFarm": KIND_FARM, "MonkeyAce": KIND_ACE}
_TARGET_MODE_MAP: Dict[str, int] = {"First": 0, "Last": 1, "Close": 2, "Strong": 3}
_ACE_PATH_MAP: Dict[str, int] = {"Circle": 0, "FigureInfinite": 1, "FigureEight": 2}
# Indices not observable from a single static live frame (ace velocity vectors & opp SMFC remaining timer)
_STATIC_FRAME_UNOBSERVED_INDICES: Tuple[int, ...] = (1013, 1014, 1024, 1026, 1027)


def _decode_env_snapshot_json(raw_bytes: bytes) -> Dict[str, Any]:
    """Decode Rust `MatchStateSnapshot` JSON payload from `EnvSnapshot.to_bytes()`."""
    magic = b"BTDBSNAP\x01"
    if raw_bytes.startswith(magic) and len(raw_bytes) >= len(magic) + 24:
        slug_len = int.from_bytes(raw_bytes[len(magic) + 20 : len(magic) + 24], "little")
        json_start = len(magic) + 24 + slug_len
        return json.loads(raw_bytes[json_start:].decode("utf-8"))
    json_start = raw_bytes.index(b"{")
    return json.loads(raw_bytes[json_start:].decode("utf-8"))


def _polyline_lengths(paths: Sequence[np.ndarray]) -> List[float]:
    lens: List[float] = []
    for wp in paths:
        arr = np.asarray(wp, dtype=np.float32)
        if arr.ndim == 2 and arr.shape[0] >= 2:
            diffs = np.diff(arr[:, :2], axis=0)
            lens.append(max(1.0, float(np.sqrt((diffs * diffs).sum(axis=1)).sum())))
        else:
            lens.append(1.0)
    return lens or [1.0]


def _bloons_from_rust_player(
    p_json: Dict[str, Any],
    ai_lens: Sequence[float],
    sent_lens: Sequence[float],
    same_paths: bool,
) -> Tuple[List[DetectedBloon], List[DetectedBloon]]:
    ai_out: List[DetectedBloon] = []
    sent_out: List[DetectedBloon] = []
    for b in p_json.get("bloons", ()):
        is_sent = bool(b.get("is_sent", False))
        lane_idx = int(b.get("lane_idx", 0))
        lens = ai_lens if (same_paths or not is_sent) else sent_lens
        total_len = lens[lane_idx % len(lens)]
        frac = min(0.9999, max(0.0, float(b["dist"]) / max(total_len, 1.0)))
        bucket = min(TRACK_BUCKETS - 1, int(frac * TRACK_BUCKETS))
        kind = _BLOON_NAME_TO_IDX.get(str(b["kind"]).lower(), 0)
        det = DetectedBloon(
            x=float(b["x"]),
            y=float(b["y"]),
            track_frac=frac,
            bucket=bucket,
            kind=kind,
            count_est=1.0,
            area=950.0,
            camo=bool(b.get("camo", False)),
            regrow=bool(b.get("regrow", False)),
            lane_idx=lane_idx,
            track_id=int(b.get("id", 0)),
            is_sent=is_sent,
            moab_hp_override=(float(b["hp"]) if kind >= 11 else None),
        )
        if is_sent:
            sent_out.append(det)
        else:
            ai_out.append(det)
    return ai_out, sent_out


def _populate_live_tracker_from_rust_snapshot(
    snap_json: Dict[str, Any],
    specs: Any,
    mprof: LiveMapProfile,
    ai_lens: Sequence[float],
    sent_lens: Sequence[float],
) -> Tuple[
    LiveStateTracker,
    List[DetectedBloon],
    List[DetectedBloon],
    List[DetectedBloon],
    List[DetectedBloon],
    List[DetectedOppTower],
    List[SendSpec],
]:
    """Reconstruct exact live-observable `LiveStateTracker` + bloons + opp towers from a Rust `MatchStateSnapshot`."""
    p0 = snap_json["players"][0]
    p1 = snap_json["players"][1]
    tracker = LiveStateTracker(specs, practice_mode=False, old_school=False, map_profile=mprof)
    tracker.round_num = int(snap_json["round"])
    tracker.time_s = float(snap_json["time_s"])
    tracker.round_start_time_s = float(snap_json["time_s"]) - float(snap_json["round_elapsed_s"])
    tracker.pregame_remaining_s = float(snap_json["pregame_remaining_s"])
    tracker.eco_timer_s = float(snap_json["eco_timer_s"])

    tracker.cash = float(p0["cash"])
    tracker.eco = float(p0["eco"])
    tracker.lives_p0 = int(p0["lives"])
    tracker.lives_p1 = int(p1["lives"])

    tracker.tower_boosts_left = int(p0["tower_boosts_left"])
    tracker.tower_boost_active_s = float(p0["tower_boost_active_s"])
    tracker.tower_boost_cd_s = float(p0["tower_boost_cooldown_s"])
    tracker.bloon_boosts_left = int(p0["bloon_boosts_left"])
    tracker.bloon_boost_active_s = float(p0["bloon_boost_active_s"])
    tracker.bloon_boost_cd_s = float(p0["bloon_boost_cooldown_s"])
    tracker.spikes_left = int(p0["spikes_left"])
    tracker.spikes_cd_s = float(p0.get("spikes_cooldown_s", 0.0))
    tracker.active_spike_pierce = float(sum(int(sp["pierce_left"]) for sp in p0.get("spike_piles", ())))

    tracker.opp_tower_boosts_left = int(p1["tower_boosts_left"])
    tracker.opp_tower_boost_active_s = float(p1["tower_boost_active_s"])
    tracker.opp_bloon_boosts_left = int(p1["bloon_boosts_left"])
    tracker.opp_bloon_boost_active_s = float(p1["bloon_boost_active_s"])

    tracker.send_cooldowns = [float(x) for x in p0.get("send_cooldowns", ())]
    tracker.target_toggle_cd_s = float(p0.get("target_toggle_cd_s", 0.0))
    tracker.ace_path_toggle_cd_s = float(p0.get("ace_path_toggle_cd_s", 0.0))
    tracker.sell_cd_s = 0.0

    # Own towers in stable 24-slot order
    own_towers: List[TrackedTower] = []
    for t in p0.get("towers", ()):
        kind = _TOWER_KIND_MAP.get(str(t["kind"]), KIND_DART)
        tt = TrackedTower(
            tower_id=int(t["id"]),
            kind=kind,
            x=float(t["x"]),
            y=float(t["y"]),
            path1=int(t["path1"]),
            path2=int(t["path2"]),
            total_invested=float(t["total_invested"]),
            ability_cd=float(t["ability_cooldown"]),
            smfc_rem=float(t["smfc_remaining_s"]),
            bank_balance=float(t["bank_balance"]),
            target_mode=_TARGET_MODE_MAP.get(str(t["target_mode"]), 0),
            ace_path=_ACE_PATH_MAP.get(str(t["flight_path"]), 0),
            ace_path_cd=float(t.get("ace_path_cd_s", 0.0)),
            obs_slot=(int(t["obs_slot"]) if int(t["obs_slot"]) < 24 else -1),
        )
        tt.plane_x = float(t.get("plane_x", t["x"]))
        tt.plane_y = float(t.get("plane_y", t["y"]))
        own_towers.append(tt)
    tracker.towers = own_towers

    # Opponent visible towers
    opp_towers: List[DetectedOppTower] = []
    for t in p1.get("towers", ()):
        kind = _TOWER_KIND_MAP.get(str(t["kind"]), KIND_DART)
        opp_towers.append(
            DetectedOppTower(
                kind=kind,
                x=float(t["x"]),
                y=float(t["y"]),
                path1=int(t["path1"]),
                path2=int(t["path2"]),
                obs_slot=(int(t["obs_slot"]) if int(t["obs_slot"]) < 24 else -1),
                plane_x=float(t.get("plane_x", t["x"])),
                plane_y=float(t.get("plane_y", t["y"])),
                smfc_active=bool(float(t.get("smfc_remaining_s", 0.0)) > 0.0),
            )
        )
    tracker.opp_towers = opp_towers

    # Screen-legal econ histories (from Rust snapshot rolling windows)
    tracker.opp_farm_sells_history = [(float(ts), float(val)) for ts, val in p1.get("farm_sells_history", ())]
    tracker.opp_sent_groups_history = [(float(ts), float(cost)) for ts, cost in p0.get("sent_groups_history", ())]
    tracker.opp_cum_visible_eco_gain = float(p0.get("cum_visible_eco_gain", 0.0))

    # Own outgoing queued sends (sitting in p1.incoming_sends)
    own_queued: List[SendSpec] = []
    tracker.send_queue = []
    for s in p1.get("incoming_sends", ()):
        tracker.send_queue.append(float(s.get("load_remaining_s", 0.1)))
        own_queued.append(
            SendSpec(
                name=str(s["bloon"]),
                bloon=str(s["bloon"]),
                camo=bool(s.get("camo", False)),
                regrow=bool(s.get("regrow", False)),
                unlock_round=1,
                lock_round=0,
                cost=float(s.get("send_cost", 0.0)),
                eco_delta=float(s.get("eco_delta", 0.0)),
                count=int(s.get("remaining", 0)),
                spacing_s=float(s.get("spacing_s", 0.1)),
                cooldown_s=0.0,
            )
        )

    same_paths = map_has_same_paths(mprof)
    self_ai, self_sent = _bloons_from_rust_player(p0, ai_lens, sent_lens, same_paths)
    opp_ai, opp_sent = _bloons_from_rust_player(p1, ai_lens, sent_lens, same_paths)
    return tracker, self_ai, self_sent, opp_ai, opp_sent, opp_towers, own_queued


def _unpack_ptr_u32(pm: np.ndarray) -> np.ndarray:
    return ((pm.astype(np.uint32)[:, None] >> np.arange(24, dtype=np.uint32)[None, :]) & np.uint32(1)) != 0


def _unpack_cand_u64(cb: np.ndarray) -> np.ndarray:
    b = np.arange(64, dtype=np.uint64)[None, :]
    return np.concatenate((((cb[:, 0:1].astype(np.uint64) >> b) & np.uint64(1)) != 0, ((cb[:, 1:2].astype(np.uint64) >> b) & np.uint64(1)) != 0), axis=1)


def _masked_argmax(logits_1d: torch.Tensor, mask_1d: np.ndarray) -> int:
    m = np.asarray(mask_1d[: int(logits_1d.shape[0])], dtype=np.bool_)
    return int(np.argmax(np.where(m, logits_1d.detach().cpu().float().numpy(), -1e9))) if np.any(m) else 0


def run_gate4_offline_dry_run(*, v5_ckpt: str, v5_ensemble_json: str, offline_frame: Path) -> Dict[str, Any]:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", RAYON_NUM_THREADS="4")
    cmd = [sys.executable, "-m", "btdb_live.run_live", "--arch", "v5",
           *(["--v5-ckpt", v5_ckpt] if v5_ckpt else ["--v5-ensemble-json", v5_ensemble_json]),
           "--offline", str(offline_frame), "--dry-run", "--cpu"]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=120)
    out = proc.stdout or ""
    sm = re.search(r"\[step\s+0000.*?Act=(\S+)\s+V=([+-]?\d+\.\d+)\s+\((\d+)\+(\d+)\+(\d+\.\d+)ms\)", out)
    mm = re.search(r"Auto-detected map='([^']+)' \(corr=([0-9.]+), side=(\w+)", out)
    det_map = mm.group(1) if mm else ""
    return {
        "passed": proc.returncode == 0 and sm is not None and det_map.strip().lower() == "offside",
        "returncode": int(proc.returncode), "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "auto_detected_map": det_map, "action": sm.group(1) if sm else "", "value_est": float(sm.group(2)) if sm else 0.0,
        "stderr_tail": (proc.stderr or "").splitlines()[-5:],
    }


def _select_lategame_fork_snapshots(
    archive_path: Path,
    target_maps: Sequence[str] = ("mondrian", "vortex"),
) -> List[Tuple[str, int, Any, Dict[str, Any]]]:
    """
    Deterministically pick the richest R20+ late-game snapshot per requested map (with 3-0/4-0/4-2
    Farms or Banks, x-3/x-4 Aces, Darts/SMFCs, and live bloons/MOABs) from a `.btdbarch` archive.
    """
    snaps, _ = load_fork_archive(str(archive_path))
    best_by_map: Dict[str, Tuple[int, int, Any, Dict[str, Any]]] = {}
    want = {s.strip().lower() for s in target_maps}
    for idx, sn in enumerate(snaps):
        slug = str(getattr(sn, "map_slug", "")).strip().lower()
        if slug not in want:
            continue
        d = _decode_env_snapshot_json(sn.to_bytes())
        rnd = int(d.get("round", 0))
        if rnd < 20:
            continue
        p0, p1 = d["players"][0], d["players"][1]
        t0, t1 = p0.get("towers", ()), p1.get("towers", ())
        b0, b1 = p0.get("bloons", ()), p1.get("bloons", ())
        farms = [t for t in t0 if t["kind"] == "BananaFarm"]
        brfs = [t for t in farms if int(t["path1"]) >= 4]
        f30 = [t for t in farms if int(t["path1"]) == 3]
        banks = [t for t in farms if int(t["path2"]) >= 3]
        aces = [t for t in t0 if t["kind"] == "MonkeyAce"]
        hi_aces = [t for t in aces if int(t["path2"]) >= 3 or int(t["path1"]) >= 3]
        darts = [t for t in t0 if t["kind"] == "DartMonkey"]
        smfcs = [t for t in darts if int(t["path2"]) >= 4]
        moabs0 = [b for b in b0 if str(b["kind"]).lower() in ("moab", "bfb", "zomg")]
        moabs1 = [b for b in b1 if str(b["kind"]).lower() in ("moab", "bfb", "zomg")]
        if (len(brfs) + len(f30) + len(banks)) < 2 or len(hi_aces) < 1 or len(darts) < 2 or (len(moabs0) + len(moabs1)) < 1:
            continue
        opp_smfc = sum(1 for t in t1 if t["kind"] == "DartMonkey" and float(t.get("smfc_remaining_s", 0.0)) > 0.0)
        score = (
            len(brfs) * 12
            + len(f30) * 5
            + len(banks) * 15
            + len(hi_aces) * 12
            + len(smfcs) * 15
            + (len(moabs0) + len(moabs1)) * 8
            + (10 if opp_smfc > 0 else 0)
            + min(len(b0), 15)
            + min(len(b1), 15)
        )
        prev = best_by_map.get(slug)
        if prev is None or score > prev[0]:
            summary = {
                "snapshot_idx": idx,
                "map_slug": slug,
                "init_round": rnd,
                "n_brf": len(brfs),
                "n_farm_30": len(f30),
                "n_bank": len(banks),
                "n_hi_ace": len(hi_aces),
                "n_smfc": len(smfcs),
                "n_opp_smfc_active": opp_smfc,
                "n_moabs_init": len(moabs0) + len(moabs1),
            }
            best_by_map[slug] = (score, idx, sn, summary)
    out: List[Tuple[str, int, Any, Dict[str, Any]]] = []
    for slug in target_maps:
        k = slug.strip().lower()
        if k in best_by_map:
            _, idx, sn, summary = best_by_map[k]
            out.append((k, idx, sn, summary))
    return out


def run_gate5_rust_parity(
    agent: V5LiveAgent,
    parity_maps: Sequence[str],
    *,
    steps_per_map: int = 120,
    tol: float = 1e-5,
    live_obs_tol: float = 1.5e-2,
    lategame_fork_archive: Optional[Path] = DEFAULT_LATEGAME_FORK_ARCHIVE,
    lategame_steps_per_snap: int = 45,
) -> Dict[str, Any]:
    import btdb_env

    dev = torch.device("cpu")
    specs = agent.specs
    s2r = build_sim2real_obs_mask(V5_OBS_DIM, dev, torch.float32)
    live_obs_cmp_mask = np.ones((V5_OBS_DIM,), dtype=np.bool_)
    for u_idx in _STATIC_FRAME_UNOBSERVED_INDICES:
        live_obs_cmp_mask[u_idx] = False

    ref_cache: Dict[Path, Tuple[Any, Dict[str, Any]]] = {}
    max_diff, max_live_obs_diff = 0.0, 0.0
    tot_aw, tot_match, tot_ill = 0, 0, 0
    tot_tmask_err, tot_pmask_err, tot_cmask_err = 0, 0, 0
    spikes_cd_parity_ok = False
    per_map: Dict[str, Any] = {}

    for mi, slug in enumerate(parity_maps):
        mprof = load_map_profile(slug, legacy_offside=False)
        ai_lens = _polyline_lengths(mprof.ai_paths)
        sent_lens = _polyline_lengths(mprof.sent_paths)
        agent.set_map(slug); agent.reset_match()
        mem = agent.active_member
        ckp = mem.ckpt_path.resolve()
        if ckp not in ref_cache:
            rm, rc = load_v5_model(str(ckp), dev, allow_hash_mismatch=True)
            ref_cache[ckp] = (rm.to(device=dev, dtype=torch.float32).eval(), rc)
        ref_m, ref_ck = ref_cache[ckp]

        env = btdb_env.VecOffsideEnv(str(DATA_DIR), 1, 6, 12000, 21, 0.0, False, [str(DATA_DIR / "maps" / f"{slug}.toml")], 0, True, False, 170001 + mi * 37)
        env.set_disable_reserve(bool(agent.disable_reserve))
        if hasattr(env, "set_wait1_only"):
            env.set_wait1_only(bool(agent.wait1_only))
        if hasattr(env, "set_forbid_subbrf_farm_p2"):
            env.set_forbid_subbrf_farm_p2(bool(agent.forbid_subbrf_farm_p2))
        cf_np, cxy_np = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
        cf_t, cxy_t = torch.from_numpy(cf_np).float(), torch.from_numpy(cxy_np).float()
        ms_ref = build_cand_map_summary(cf_t).float() if mem.map_summary_dim > 0 else None
        sk_ref, ms_ad = ref_m.encode_oracle_static_keys(cf_t), (mem.map_summary_cache[slug] if mem.map_summary_dim > 0 else None)
        m_diff = max(float(np.max(np.abs(agent.oracle_table.cand_feats - cf_np[0]))), float(np.max(np.abs(agent.oracle_table.cand_xy - cxy_np[0]))),
                     float((ms_ad - ms_ref).abs().max().item()) if (ms_ad is not None and ms_ref is not None) else 0.0)

        obs_u16, tm_np, pm_np, cand_np = np.empty((1, V5_OBS_DIM), np.uint16), np.empty((1, V5_NUM_TYPES), np.bool_), np.empty((1, V5_NUM_PTR_TYPES), np.uint32), np.empty((1, 3, 2), np.uint64)
        rew_np, done_np, rnd_np, win_np = np.empty((1,), np.float32), np.empty((1,), np.float32), np.empty((1,), np.int32), np.empty((1,), np.int32)
        aw_np, dt_np, mids_np = np.ones((1,), np.uint8), np.ones((1,), np.uint8), np.empty((1,), np.int64)
        env.reset_v5_into_bf16(obs_u16, tm_np, pm_np, place_mode="oracle_ptr", cand_bits_p0=cand_np, map_ids=mids_np)
        aw_np.fill(1)
        agent.hx, agent.hc = mem.model.init_hidden(1, dev, torch.float32), mem.model.init_critic_hidden(1, dev, torch.float32)
        z_role = str(ref_ck.get("strategy_z", "") or "")
        z_ref = make_strategy_z_tensor(z_role, 1, int(getattr(ref_m, "z_dim", 0)), dev, torch.float32) if z_role else None
        m_aw, m_match, m_ill = 0, 0, 0
        m_live_obs_diff = 0.0
        m_tmask_err, m_pmask_err, m_cmask_err = 0, 0, 0

        for _ in range(steps_per_map * 12):
            if m_aw >= steps_per_map: break
            if aw_np[0] == 0:
                env.step_v5_into_bf16(np.zeros(1, np.int64), np.zeros(1, np.int64), np.zeros(1, np.int64), None, None, None,
                                      obs_u16, tm_np, pm_np, rew_np, done_np, rnd_np, win_np, aw_np, dt_np, place_mode="oracle_ptr", cand_bits_p0=cand_np, map_ids=mids_np)
                if done_np[0] > 0.5: break
                continue
            obs_raw = torch.from_numpy(obs_u16).view(torch.bfloat16).float()
            obs_ref, obs_ad_np = apply_sim2real_obs_mask(obs_raw, s2r), apply_v5_sim2real_mask_np(obs_raw[0].numpy())
            m_diff = max(m_diff, float(np.max(np.abs(obs_ad_np - obs_ref[0].numpy()))))
            tmask = tm_np[0].copy()
            if agent.disable_reserve: tmask[18:24] = False
            if agent.wait1_only: tmask[1:3] = False
            if agent.forbid_farm: tmask[4] = tmask[21] = False
            pmasks, cmasks = _unpack_ptr_u32(pm_np[0]), _unpack_cand_u64(cand_np[0])

            # True Live-Obs & Live-Mask Parity: reconstruct LiveStateTracker from Rust snapshot and
            # route through `build_v5_live_obs` + `build_v5_live_masks`!
            snap_json = _decode_env_snapshot_json(env.snapshot_env(0).to_bytes())
            tr_live, s_ai, s_sent, o_ai, o_sent, o_towers, q_sends = _populate_live_tracker_from_rust_snapshot(
                snap_json, specs, mprof, ai_lens, sent_lens
            )
            slots_live = sync_stable_tower_slots(tr_live.towers)
            live_obs = build_v5_live_obs(
                tr_live,
                self_ai_bloons=s_ai,
                self_sent_bloons=s_sent,
                opp_ai_bloons=o_ai,
                opp_sent_bloons=o_sent,
                opp_towers=o_towers,
                map_profile=mprof,
                own_queued_sends=q_sends,
                slot_towers=slots_live,
            )
            live_tmask, live_pmasks, live_cmasks = build_v5_live_masks(
                tr_live,
                agent.oracle_table,
                allow_sends=True,
                disable_reserve=bool(agent.disable_reserve),
                wait1_only=bool(agent.wait1_only),
                forbid_farm=bool(agent.forbid_farm),
                forbid_subbrf_farm_p2=bool(agent.forbid_subbrf_farm_p2),
                slot_towers=slots_live,
            )
            live_obs_bf16 = torch.from_numpy(live_obs).to(torch.bfloat16).float().numpy()
            obs_ref_np = obs_ref[0].numpy()
            step_live_diff = float(np.max(np.abs(live_obs_bf16[live_obs_cmp_mask] - obs_ref_np[live_obs_cmp_mask])))
            m_live_obs_diff = max(m_live_obs_diff, step_live_diff)
            m_tmask_err += int(np.count_nonzero(live_tmask != tmask))
            m_pmask_err += int(np.count_nonzero(live_pmasks != pmasks))
            m_cmask_err += int(np.count_nonzero(live_cmasks != cmasks))

            pm_c = torch.from_numpy(np.asarray(pmasks[:2], np.bool_)).unsqueeze(0) if mem.legal_target_cond else None
            hx0, hc0 = agent.hx.clone(), agent.hc.clone()
            with torch.no_grad():
                r_tl, r_ho, r_hx = ref_m.forward_actor_step(obs_ref, hx0, z=z_ref, map_summary=ms_ref, ptr_mask=pm_c)
                r_rv, r_hc = ref_m.forward_critic_step(obs_ref, hc0, z=z_ref, map_summary=ms_ref)
                r_val, r_at = float(ref_m.value_from_raw(r_rv).item()), _masked_argmax(r_tl[0], tmask)
                ad_obs = torch.from_numpy(obs_ad_np).unsqueeze(0)
                a_tl, a_ho, _ = mem.model.forward_actor_step(ad_obs, hx0, z=agent._strategy_z_tensor(mem), map_summary=ms_ad, ptr_mask=pm_c)
                m_diff = max(m_diff, float((a_tl - r_tl).abs().max().item()))
            dec = agent.act(obs_ad_np, tmask, pmasks, cmasks, map_profile=mprof, deterministic=True)
            m_diff = max(m_diff, float((agent.hx - r_hx).abs().max().item()), float((agent.hc - r_hc).abs().max().item()), abs(float(dec.value_est) - r_val))
            ok, match, arg1 = (0 <= dec.act_type < V5_NUM_TYPES and bool(tmask[dec.act_type])), (dec.act_type == r_at), 0
            if dec.act_type in V5_PLACE_TYPES:
                ks, ci = dec.act_type - 3, int(dec.oracle_cand_idx or 0)
                ok = ok and (0 <= ci < V5_ORACLE_K) and bool(cmasks[ks, ci])
                with torch.no_grad():
                    ts, m0 = torch.tensor([ks], dtype=torch.long), torch.tensor([0], dtype=torch.long)
                    r_cl = ref_m.oracle_place_logits(r_ho, obs_ref[:, :V5_OBS_DIM], ts, m0, sk_ref, cxy_t)
                    a_sk, a_cxy = mem.oracle_keys_cache[slug]
                    a_cl = mem.model.oracle_place_logits(a_ho, ad_obs[:, :V5_OBS_DIM], ts, m0, a_sk, a_cxy)
                m_diff, match, arg1 = max(m_diff, float((a_cl - r_cl).abs().max().item())), (match and ci == _masked_argmax(r_cl[0], cmasks[ks])), ci
            elif V5_PTR_TYPE_START <= dec.act_type < V5_PTR_TYPE_START + V5_NUM_PTR_TYPES:
                vi, ps = dec.act_type - V5_PTR_TYPE_START, int(dec.ptr_slot or 0)
                ok = ok and (0 <= ps < 24) and bool(pmasks[vi, ps])
                with torch.no_grad():
                    vt = torch.tensor([vi], dtype=torch.long)
                    r_pl, a_pl = ref_m.tower_ptr_logits(r_ho, obs_ref[:, :V5_OBS_DIM], vt), mem.model.tower_ptr_logits(a_ho, ad_obs[:, :V5_OBS_DIM], vt)
                m_diff, match, arg1 = max(m_diff, float((a_pl - r_pl).abs().max().item())), (match and ps == _masked_argmax(r_pl[0], pmasks[vi])), ps
            m_aw, m_match, m_ill = m_aw + 1, m_match + int(match), m_ill + int(not ok)
            env.step_v5_into_bf16(np.array([dec.act_type], np.int64), np.array([arg1], np.int64), np.zeros(1, np.int64), None, None, None,
                                  obs_u16, tm_np, pm_np, rew_np, done_np, rnd_np, win_np, aw_np, dt_np, place_mode="oracle_ptr", cand_bits_p0=cand_np, map_ids=mids_np)
            if done_np[0] > 0.5: break

        # Explicit 4.0s Road Spikes cooldown parity check on map 0 (`PlaceSpikesSentExit` -> masked for 4.0s in BOTH Rust & live!)
        if mi == 0:
            env_sp = btdb_env.VecOffsideEnv(str(DATA_DIR), 1, 6, 12000, 21, 0.0, False, [str(DATA_DIR / "maps" / f"{slug}.toml")], 0, True, False, 991234)
            env_sp.set_disable_reserve(True)
            env_sp.reset_v5_into_bf16(obs_u16, tm_np, pm_np, place_mode="oracle_ptr", cand_bits_p0=cand_np, map_ids=mids_np)
            # Advance past 8.0s pregame (28 macro steps = 8.4s)
            for _ in range(28):
                env_sp.step_v5_into_bf16(np.zeros(1, np.int64), np.zeros(1, np.int64), np.zeros(1, np.int64), None, None, None,
                                         obs_u16, tm_np, pm_np, rew_np, done_np, rnd_np, win_np, aw_np, dt_np, place_mode="oracle_ptr", cand_bits_p0=cand_np, map_ids=mids_np)
            if bool(tm_np[0, 26]):
                # Place spikes (act_type=26) -> Rust sets 4.0s spikes_cooldown_s & masks [26, 27]
                env_sp.step_v5_into_bf16(np.array([26], np.int64), np.zeros(1, np.int64), np.zeros(1, np.int64), None, None, None,
                                         obs_u16, tm_np, pm_np, rew_np, done_np, rnd_np, win_np, aw_np, dt_np, place_mode="oracle_ptr", cand_bits_p0=cand_np, map_ids=mids_np)
                sp_snap = _decode_env_snapshot_json(env_sp.snapshot_env(0).to_bytes())
                sp_tr, *_ = _populate_live_tracker_from_rust_snapshot(sp_snap, specs, mprof, ai_lens, sent_lens)
                sp_live_tm, _, _ = build_v5_live_masks(sp_tr, agent.oracle_table, allow_sends=True, disable_reserve=True)
                spikes_cd_parity_ok = (
                    sp_tr.spikes_cd_s > 3.5
                    and (not bool(tm_np[0, 26]))
                    and (not bool(tm_np[0, 27]))
                    and (not bool(sp_live_tm[26]))
                    and (not bool(sp_live_tm[27]))
                    and bool(np.array_equal(sp_live_tm, tm_np[0]))
                )

        max_diff = max(max_diff, m_diff)
        max_live_obs_diff = max(max_live_obs_diff, m_live_obs_diff)
        tot_aw, tot_match, tot_ill = tot_aw + m_aw, tot_match + m_match, tot_ill + m_ill
        tot_tmask_err += m_tmask_err
        tot_pmask_err += m_pmask_err
        tot_cmask_err += m_cmask_err
        per_map[slug] = {
            "awake_steps": m_aw,
            "max_abs_diff": m_diff,
            "max_live_obs_diff": m_live_obs_diff,
            "live_type_mask_mismatches": m_tmask_err,
            "live_ptr_mask_mismatches": m_pmask_err,
            "live_cand_mask_mismatches": m_cmask_err,
            "illegal_actions": m_ill,
            "argmax_match_pct": round(100.0 * m_match / max(m_aw, 1), 2),
        }

    # Late-game R20+ fork snapshot parity (BRFs/Plantations/Aces/SMFCs/MOABs/ZOMGs on Mondrian & Vortex)
    lg_steps, lg_match, lg_ill = 0, 0, 0
    lg_max_abs_diff, lg_max_live_obs_diff = 0.0, 0.0
    lg_tmask_err, lg_pmask_err, lg_cmask_err = 0, 0, 0
    lg_min_round, lg_max_round = 9999, 0
    lg_details: Dict[str, Any] = {}
    if lategame_fork_archive is not None and Path(lategame_fork_archive).is_file():
        lg_snaps = _select_lategame_fork_snapshots(Path(lategame_fork_archive), target_maps=("mondrian", "vortex"))
        for si, (slug, snap_idx, snap_obj, snap_meta) in enumerate(lg_snaps):
            mprof = load_map_profile(slug, legacy_offside=False)
            ai_lens = _polyline_lengths(mprof.ai_paths)
            sent_lens = _polyline_lengths(mprof.sent_paths)
            agent.set_map(slug)
            agent.reset_match()
            mem = agent.active_member
            ckp = mem.ckpt_path.resolve()
            if ckp not in ref_cache:
                rm, rc = load_v5_model(str(ckp), dev, allow_hash_mismatch=True)
                ref_cache[ckp] = (rm.to(device=dev, dtype=torch.float32).eval(), rc)
            ref_m, ref_ck = ref_cache[ckp]

            env_lg = btdb_env.VecOffsideEnv(
                str(DATA_DIR), 1, 6, 42000, 21, 0.0, False,
                [str(DATA_DIR / "maps" / f"{slug}.toml")], 0, True, False, 270001 + si * 41,
            )
            env_lg.set_disable_reserve(bool(agent.disable_reserve))
            if hasattr(env_lg, "set_wait1_only"):
                env_lg.set_wait1_only(bool(agent.wait1_only))
            if hasattr(env_lg, "set_forbid_subbrf_farm_p2"):
                env_lg.set_forbid_subbrf_farm_p2(bool(agent.forbid_subbrf_farm_p2))
            cf_np, cxy_np = env_lg.v5_oracle_table(V5_ORACLE_K_DEFAULT)
            cf_t, cxy_t = torch.from_numpy(cf_np).float(), torch.from_numpy(cxy_np).float()
            ms_ref = build_cand_map_summary(cf_t).float() if mem.map_summary_dim > 0 else None
            sk_ref, ms_ad = ref_m.encode_oracle_static_keys(cf_t), (mem.map_summary_cache[slug] if mem.map_summary_dim > 0 else None)

            obs_u16 = np.empty((1, V5_OBS_DIM), np.uint16)
            tm_np = np.empty((1, V5_NUM_TYPES), np.bool_)
            pm_np = np.empty((1, V5_NUM_PTR_TYPES), np.uint32)
            cand_np = np.empty((1, 3, 2), np.uint64)
            rew_np, done_np = np.empty((1,), np.float32), np.empty((1,), np.float32)
            rnd_np, win_np = np.empty((1,), np.int32), np.empty((1,), np.int32)
            aw_np, dt_np, mids_np = np.ones((1,), np.uint8), np.ones((1,), np.uint8), np.empty((1,), np.int64)

            env_lg.restore_env(0, snap_obj)
            env_lg.extract_obs_v5_into_bf16(obs_u16, tm_np, pm_np, place_mode="oracle_ptr", cand_bits_p0=cand_np, map_ids=mids_np)
            aw_np.fill(1)
            agent.hx, agent.hc = mem.model.init_hidden(1, dev, torch.float32), mem.model.init_critic_hidden(1, dev, torch.float32)
            z_role = str(ref_ck.get("strategy_z", "") or "")
            z_ref = make_strategy_z_tensor(z_role, 1, int(getattr(ref_m, "z_dim", 0)), dev, torch.float32) if z_role else None

            s_aw, s_match, s_ill = 0, 0, 0
            s_diff, s_live_diff = 0.0, 0.0
            s_tm_err, s_pm_err, s_cm_err = 0, 0, 0
            s_rmin, s_rmax = 9999, 0

            for _ in range(lategame_steps_per_snap * 12):
                if s_aw >= lategame_steps_per_snap:
                    break
                if aw_np[0] == 0:
                    env_lg.step_v5_into_bf16(
                        np.zeros(1, np.int64), np.zeros(1, np.int64), np.zeros(1, np.int64), None, None, None,
                        obs_u16, tm_np, pm_np, rew_np, done_np, rnd_np, win_np, aw_np, dt_np,
                        place_mode="oracle_ptr", cand_bits_p0=cand_np, map_ids=mids_np,
                    )
                    if done_np[0] > 0.5:
                        break
                    continue

                obs_raw = torch.from_numpy(obs_u16).view(torch.bfloat16).float()
                obs_ref, obs_ad_np = apply_sim2real_obs_mask(obs_raw, s2r), apply_v5_sim2real_mask_np(obs_raw[0].numpy())
                s_diff = max(s_diff, float(np.max(np.abs(obs_ad_np - obs_ref[0].numpy()))))
                tmask = tm_np[0].copy()
                if agent.disable_reserve: tmask[18:24] = False
                if agent.wait1_only: tmask[1:3] = False
                if agent.forbid_farm: tmask[4] = tmask[21] = False
                pmasks, cmasks = _unpack_ptr_u32(pm_np[0]), _unpack_cand_u64(cand_np[0])

                snap_json = _decode_env_snapshot_json(env_lg.snapshot_env(0).to_bytes())
                cur_r = int(snap_json["round"])
                s_rmin, s_rmax = min(s_rmin, cur_r), max(s_rmax, cur_r)
                tr_live, s_ai, s_sent, o_ai, o_sent, o_towers, q_sends = _populate_live_tracker_from_rust_snapshot(
                    snap_json, specs, mprof, ai_lens, sent_lens
                )
                slots_live = sync_stable_tower_slots(tr_live.towers)
                live_obs = build_v5_live_obs(
                    tr_live,
                    self_ai_bloons=s_ai,
                    self_sent_bloons=s_sent,
                    opp_ai_bloons=o_ai,
                    opp_sent_bloons=o_sent,
                    opp_towers=o_towers,
                    map_profile=mprof,
                    own_queued_sends=q_sends,
                    slot_towers=slots_live,
                )
                live_tmask, live_pmasks, live_cmasks = build_v5_live_masks(
                    tr_live,
                    agent.oracle_table,
                    allow_sends=True,
                    disable_reserve=bool(agent.disable_reserve),
                    wait1_only=bool(agent.wait1_only),
                    forbid_farm=bool(agent.forbid_farm),
                    forbid_subbrf_farm_p2=bool(agent.forbid_subbrf_farm_p2),
                    slot_towers=slots_live,
                )
                live_obs_bf16 = torch.from_numpy(live_obs).to(torch.bfloat16).float().numpy()
                obs_ref_np = obs_ref[0].numpy()
                step_live_diff = float(np.max(np.abs(live_obs_bf16[live_obs_cmp_mask] - obs_ref_np[live_obs_cmp_mask])))
                s_live_diff = max(s_live_diff, step_live_diff)
                s_tm_err += int(np.count_nonzero(live_tmask != tmask))
                s_pm_err += int(np.count_nonzero(live_pmasks != pmasks))
                s_cm_err += int(np.count_nonzero(live_cmasks != cmasks))

                pm_c = torch.from_numpy(np.asarray(pmasks[:2], np.bool_)).unsqueeze(0) if mem.legal_target_cond else None
                hx0, hc0 = agent.hx.clone(), agent.hc.clone()
                with torch.no_grad():
                    r_tl, r_ho, r_hx = ref_m.forward_actor_step(obs_ref, hx0, z=z_ref, map_summary=ms_ref, ptr_mask=pm_c)
                    r_rv, r_hc = ref_m.forward_critic_step(obs_ref, hc0, z=z_ref, map_summary=ms_ref)
                    r_val, r_at = float(ref_m.value_from_raw(r_rv).item()), _masked_argmax(r_tl[0], tmask)
                    ad_obs = torch.from_numpy(obs_ad_np).unsqueeze(0)
                    a_tl, a_ho, _ = mem.model.forward_actor_step(ad_obs, hx0, z=agent._strategy_z_tensor(mem), map_summary=ms_ad, ptr_mask=pm_c)
                    s_diff = max(s_diff, float((a_tl - r_tl).abs().max().item()))
                dec = agent.act(obs_ad_np, tmask, pmasks, cmasks, map_profile=mprof, deterministic=True)
                s_diff = max(s_diff, float((agent.hx - r_hx).abs().max().item()), float((agent.hc - r_hc).abs().max().item()), abs(float(dec.value_est) - r_val))
                ok, match, arg1 = (0 <= dec.act_type < V5_NUM_TYPES and bool(tmask[dec.act_type])), (dec.act_type == r_at), 0
                if dec.act_type in V5_PLACE_TYPES:
                    ks, ci = dec.act_type - 3, int(dec.oracle_cand_idx or 0)
                    ok = ok and (0 <= ci < V5_ORACLE_K) and bool(cmasks[ks, ci])
                    with torch.no_grad():
                        ts, m0 = torch.tensor([ks], dtype=torch.long), torch.tensor([0], dtype=torch.long)
                        r_cl = ref_m.oracle_place_logits(r_ho, obs_ref[:, :V5_OBS_DIM], ts, m0, sk_ref, cxy_t)
                        a_sk, a_cxy = mem.oracle_keys_cache[slug]
                        a_cl = mem.model.oracle_place_logits(a_ho, ad_obs[:, :V5_OBS_DIM], ts, m0, a_sk, a_cxy)
                    s_diff, match, arg1 = max(s_diff, float((a_cl - r_cl).abs().max().item())), (match and ci == _masked_argmax(r_cl[0], cmasks[ks])), ci
                elif V5_PTR_TYPE_START <= dec.act_type < V5_PTR_TYPE_START + V5_NUM_PTR_TYPES:
                    vi, ps = dec.act_type - V5_PTR_TYPE_START, int(dec.ptr_slot or 0)
                    ok = ok and (0 <= ps < 24) and bool(pmasks[vi, ps])
                    with torch.no_grad():
                        vt = torch.tensor([vi], dtype=torch.long)
                        r_pl, a_pl = ref_m.tower_ptr_logits(r_ho, obs_ref[:, :V5_OBS_DIM], vt), mem.model.tower_ptr_logits(a_ho, ad_obs[:, :V5_OBS_DIM], vt)
                    s_diff, match, arg1 = max(s_diff, float((a_pl - r_pl).abs().max().item())), (match and ps == _masked_argmax(r_pl[0], pmasks[vi])), ps

                s_aw, s_match, s_ill = s_aw + 1, s_match + int(match), s_ill + int(not ok)
                env_lg.step_v5_into_bf16(
                    np.array([dec.act_type], np.int64), np.array([arg1], np.int64), np.zeros(1, np.int64), None, None, None,
                    obs_u16, tm_np, pm_np, rew_np, done_np, rnd_np, win_np, aw_np, dt_np,
                    place_mode="oracle_ptr", cand_bits_p0=cand_np, map_ids=mids_np,
                )
                if done_np[0] > 0.5:
                    break

            lg_steps += s_aw
            lg_match += s_match
            lg_ill += s_ill
            lg_max_abs_diff = max(lg_max_abs_diff, s_diff)
            lg_max_live_obs_diff = max(lg_max_live_obs_diff, s_live_diff)
            lg_tmask_err += s_tm_err
            lg_pmask_err += s_pm_err
            lg_cmask_err += s_cm_err
            if s_aw > 0:
                lg_min_round = min(lg_min_round, s_rmin)
                lg_max_round = max(lg_max_round, s_rmax)
            lg_details[f"{slug}_snap{snap_idx}"] = {
                **snap_meta,
                "awake_steps": s_aw,
                "round_range": f"R{s_rmin}..R{s_rmax}" if s_aw > 0 else "none",
                "max_abs_diff": s_diff,
                "max_live_obs_diff": s_live_diff,
                "live_type_mask_mismatches": s_tm_err,
                "live_ptr_mask_mismatches": s_pm_err,
                "live_cand_mask_mismatches": s_cm_err,
                "illegal_actions": s_ill,
                "argmax_match_pct": round(100.0 * s_match / max(s_aw, 1), 2),
            }

    lg_mask_mismatches = lg_tmask_err + lg_pmask_err + lg_cmask_err
    lg_round_range = f"R{lg_min_round}..R{lg_max_round}" if lg_steps > 0 else "none"
    max_diff = max(max_diff, lg_max_abs_diff)
    max_live_obs_diff = max(max_live_obs_diff, lg_max_live_obs_diff)
    tot_tmask_err += lg_tmask_err
    tot_pmask_err += lg_pmask_err
    tot_cmask_err += lg_cmask_err
    tot_ill += lg_ill

    return {
        "maps_tested": len(parity_maps),
        "total_awake_steps": tot_aw,
        "max_abs_diff": max_diff,
        "tol": tol,
        "max_live_obs_diff": max_live_obs_diff,
        "live_obs_tol": live_obs_tol,
        "live_type_mask_mismatches": tot_tmask_err,
        "live_ptr_mask_mismatches": tot_pmask_err,
        "live_cand_mask_mismatches": tot_cmask_err,
        "spikes_cd_4s_parity_ok": spikes_cd_parity_ok,
        "lategame_fork_steps": lg_steps,
        "lategame_max_abs_diff": lg_max_abs_diff,
        "lategame_max_live_obs_diff": lg_max_live_obs_diff,
        "lategame_mask_mismatches": lg_mask_mismatches,
        "lategame_round_range": lg_round_range,
        "lategame_illegal_actions": lg_ill,
        "lategame_argmax_match_pct": round(100.0 * lg_match / max(lg_steps, 1), 2),
        "lategame_snapshots": lg_details,
        "illegal_actions": tot_ill,
        "argmax_match_pct": round(100.0 * (tot_match + lg_match) / max(tot_aw + lg_steps, 1), 2),
        "per_map": per_map,
        "passed": (
            tot_aw > 0
            and lg_steps > 0
            and max_diff < tol
            and max_live_obs_diff == 0.0
            and lg_max_live_obs_diff == 0.0
            and tot_tmask_err == 0
            and tot_pmask_err == 0
            and tot_cmask_err == 0
            and lg_mask_mismatches == 0
            and spikes_cd_parity_ok
            and tot_ill == 0
            and tot_match == tot_aw
            and lg_match == lg_steps
        ),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="CPU-Only 66-Map btdb_live Release Verifier (5 Gates).")
    ap.add_argument("--v5-ckpt", type=str, default=""); ap.add_argument("--v5-ensemble-json", type=str, default="")
    ap.add_argument("--ticks-per-map", type=int, default=10); ap.add_argument("--parity-steps", type=int, default=120)
    ap.add_argument("--parity-maps", type=str, default="offside,bloon_circles,battle_park,battle_river,a_game")
    ap.add_argument("--lategame-fork-archive", type=str, default=str(DEFAULT_LATEGAME_FORK_ARCHIVE))
    ap.add_argument("--lategame-steps", type=int, default=45)
    ap.add_argument("--offline-frame", type=str, default=str(DEFAULT_OFFLINE_FRAME)); ap.add_argument("--budget-ms", type=float, default=300.0)
    ap.add_argument("--out-json", type=str, default="")
    args = ap.parse_args(argv)
    if bool(args.v5_ckpt) == bool(args.v5_ensemble_json): ap.error("Provide exactly one of --v5-ckpt or --v5-ensemble-json.")
    t0, specs = time.perf_counter(), load_specs()
    agent = V5LiveAgent(ckpt_path=(args.v5_ckpt or None), ensemble_json=(args.v5_ensemble_json or None), map_slug=ALL_ACTIVE_MAPS[0], device="cpu", deterministic=True, seed=2026, specs=specs)
    g1 = benchmark_cold_oracle_and_summary(ALL_ACTIVE_MAPS)
    g2 = benchmark_agent_across_maps(agent, ALL_ACTIVE_MAPS, ticks_per_map=args.ticks_per_map, specs=specs, budget_ms=args.budget_ms)
    g3 = verify_52_action_decoding_all_maps(agent, ALL_ACTIVE_MAPS, specs=specs)
    g4 = run_gate4_offline_dry_run(v5_ckpt=args.v5_ckpt, v5_ensemble_json=args.v5_ensemble_json, offline_frame=Path(args.offline_frame))
    g5 = run_gate5_rust_parity(
        agent,
        [s.strip() for s in args.parity_maps.split(",") if s.strip()],
        steps_per_map=args.parity_steps,
        lategame_fork_archive=(Path(args.lategame_fork_archive) if args.lategame_fork_archive else None),
        lategame_steps_per_snap=int(args.lategame_steps),
    )
    rep = {"timestamp_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "target": args.v5_ckpt or args.v5_ensemble_json,
           "device": "cpu", "wall_s": round(time.perf_counter() - t0, 2), "all_passed": all(g["passed"] for g in (g1, g2, g3, g4, g5)),
           "gate1_cold_oracle_summary": g1, "gate2_agent_66map_bench": g2, "gate3_52action_decode": g3, "gate4_offline_dry_run": g4, "gate5_rust_btdb_env_parity": g5}
    print(json.dumps({
        "all_passed": rep["all_passed"], "wall_s": rep["wall_s"],
        "g1_oracle_66": {"passed": g1["passed"], "maps": g1["maps_tested"], "nans": g1["nan_count"], "empty_pools": g1["zero_valid_pools"]},
        "g2_bench_66": {"passed": g2["passed"], "ticks": g2["total_ticks"], "max_ms": g2["tick_latency_ms"]["max_ms"], "p99_ms": g2["tick_latency_ms"]["p99_ms"]},
        "g3_decode_52": {"passed": g3["passed"], "types": f"{g3['action_types_covered']}/{g3['action_types_total']}", "oob": g3["oob_click_count"] + g3["oob_canonical_count"], "crashes": g3["crash_count"]},
        "g4_offline_dry": {"passed": g4["passed"], "rc": g4["returncode"], "map": g4["auto_detected_map"], "act": g4["action"], "v": g4["value_est"]},
        "g5_rust_parity": {
            "passed": g5["passed"],
            "maps": g5["maps_tested"],
            "steps": g5["total_awake_steps"],
            "max_abs_diff": g5["max_abs_diff"],
            "max_live_obs_diff": g5["max_live_obs_diff"],
            "mask_mismatches": g5["live_type_mask_mismatches"] + g5["live_ptr_mask_mismatches"] + g5["live_cand_mask_mismatches"],
            "spikes_cd_4s_ok": g5["spikes_cd_4s_parity_ok"],
            "lategame_fork_steps": g5["lategame_fork_steps"],
            "lategame_max_live_obs_diff": g5["lategame_max_live_obs_diff"],
            "lategame_mask_mismatches": g5["lategame_mask_mismatches"],
            "lategame_round_range": g5["lategame_round_range"],
            "illegal": g5["illegal_actions"],
            "argmax_pct": g5["argmax_match_pct"],
        },
    }, indent=2))
    if args.out_json:
        out_p = Path(args.out_json); out_p.parent.mkdir(parents=True, exist_ok=True); out_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return 0 if rep["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
