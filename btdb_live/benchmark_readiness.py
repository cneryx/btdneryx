"""
CPU-Only 66-Map Live-Play Latency, Action-Decoding & Readiness Stress Benchmark (`btdb_live`).

Stress-tests the full V5 live inference stack (`v5_adapter.py`, `state_tracker.py`,
`executor.py`, `config.py`, `map_loader.py`, and `run_live.py`) strictly on CPU
(`CUDA_VISIBLE_DEVICES=""`, `device="cpu"`) across all 66 active maps in `data/oracle_cache/`:

  1. Cold oracle table (`data/oracle_cache/*_k128_f17_v2.json`) + `build_cand_map_summary`
     load latency (`p50/p95/p99/max ms`) across all 66 maps.
  2. Real R13 `deploy_minimax` Post-Main ensemble (`3` members: `r13_s1_gen`, `r13_s2_jugg`,
     `r12_s1`) exported via `scripts/export_deploy_bundle.py` to a temporary bundle path,
     benchmarked for `10` ticks/map across all `66/66` maps vs the `300 ms` BTDB1 tick budget.
  3. Synthetic R14 `map_summary_dim=48` checkpoint warm-started from `r13_s1_gen` via
     `load_cand_map_summary_state_strict_compat` (verified `0.00e+00` warm-start drift),
     saved to a temporary directory, and benchmarked for `10` ticks/map across all `66/66` maps.
  4. Exhaustive 52-type V5 action-decoding & playfield-bounds verification across all 66 maps
     (including every valid `oracle_ptr` placement candidate, all pointer verbs, abilities,
     boosts, spikes, reserve ops, and all 24 Bloon Sends including #24 `GroupedRainbows`)
     checking 0 crashes, 0 out-of-bounds clicks in `[0, 800]x[0, 600]`, and 0 NaNs.
  5. End-to-end offline dry-run check via `btdb_live/run_live.py --offline ... --dry-run`.

Usage (CPU-only):
    $env:CUDA_VISIBLE_DEVICES=""; $env:RAYON_NUM_THREADS="4"
    .venv/Scripts/python.exe -m btdb_live.benchmark_readiness
"""

from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
import datetime as _dt
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

# Strictly enforce CPU-only execution before heavy torch work
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("RAYON_NUM_THREADS", "4")

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from btdb_live import executor as executor_mod
from btdb_live.capture import ClientRect
from btdb_live.config import (
    BLOON_KIND_LEAD,
    DATA_DIR,
    MAP_HEIGHT,
    MAP_WIDTH,
    V5_ACTION_NAMES,
    V5_NUM_SENDS,
    V5_NUM_TYPES,
    V5_OBS_DIM,
    V5_SEND_TYPE_START,
    LiveGameSpecs,
    load_specs,
)
from btdb_live.executor import LiveExecutor
from btdb_live.map_loader import LiveMapProfile, load_map_profile
from btdb_live.state_tracker import (
    KIND_ACE,
    KIND_DART,
    KIND_FARM,
    LiveStateTracker,
    TrackedTower,
)
from btdb_live.v5_adapter import (
    V5DecodedAction,
    V5LiveAgent,
    V5OracleTable,
    V5ReserveIntent,
    build_v5_live_masks,
    build_v5_live_obs,
    load_v5_oracle_table,
    sync_stable_tower_slots,
)
from btdb_live.vision import DetectedBloon, DetectedOppTower
from rl.cand_map_summary import (
    CAND_MAP_SUMMARY_DIM,
    build_cand_map_summary,
    load_cand_map_summary_state_strict_compat,
)
from rl.map_partitions import ALL_ACTIVE_MAPS, classify_map_slug
from rl.train_v5 import V5DFAGruPolicy
from scripts.export_deploy_bundle import export_deploy_bundle


DEFAULT_PAYOFF_JSON = (
    PROJECT_ROOT / "logs" / "r13_orthogonal" / "payoff_post_main_deploy_minimax.json"
)
DEFAULT_WARMSTART_CKPT = (
    PROJECT_ROOT
    / "checkpoints_r13_orthogonal"
    / "post_main_league"
    / "r13_s1_gen.pt"
)
DEFAULT_OFFLINE_FRAME = PROJECT_ROOT / "calibration" / "offside_live_frame.png"

# BTDB1 live tick budget (frame_skip=6 at 20Hz sim / 300ms decision envelope)
DEFAULT_TICK_BUDGET_MS = 300.0
PLAYFIELD_SCREEN_W = 800
PLAYFIELD_SCREEN_H = 600


# ---------------------------------------------------------------------------
# Process Memory & Percentile Utilities
# ---------------------------------------------------------------------------


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def get_process_memory_mb() -> Tuple[float, float]:
    """Return `(current_rss_mb, peak_rss_mb)` on Windows via Win32 `GetProcessMemoryInfo`."""
    if os.name == "nt":
        try:
            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi = ctypes.windll.psapi
            psapi.GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
                wintypes.DWORD,
            ]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            pmc = _PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(pmc)
            ok = psapi.GetProcessMemoryInfo(
                k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb
            )
            if ok:
                scale = 1.0 / (1024.0 * 1024.0)
                return float(pmc.WorkingSetSize) * scale, float(pmc.PeakWorkingSetSize) * scale
        except Exception:
            pass
    return 0.0, 0.0


def summarize_latencies_ms(samples_ms: Sequence[float]) -> Dict[str, float]:
    """Compute crisp latency summary (`count`, `mean`, `p50`, `p95`, `p99`, `max`, `min` in ms)."""
    arr = np.asarray(samples_ms, dtype=np.float64)
    if arr.size == 0:
        return {
            "count": 0,
            "min_ms": 0.0,
            "mean_ms": 0.0,
            "p50_ms": 0.0,
            "p95_ms": 0.0,
            "p99_ms": 0.0,
            "max_ms": 0.0,
        }
    return {
        "count": int(arr.size),
        "min_ms": round(float(np.min(arr)), 4),
        "mean_ms": round(float(np.mean(arr)), 4),
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "p99_ms": round(float(np.percentile(arr, 99)), 4),
        "max_ms": round(float(np.max(arr)), 4),
    }


# ---------------------------------------------------------------------------
# Virtual Click-Recording Executor (Zero Win32 Side Effects)
# ---------------------------------------------------------------------------


class RecordingExecutor(LiveExecutor):
    """
    Zero-side-effect `LiveExecutor` subclass that executes the full `execute_plan`
    control flow and captures every generated mouse click / move / keystroke without
    ever calling Win32 `SendInput`, `SetCursorPos`, or `GetAsyncKeyState`.
    """

    def __init__(self, player_side: str = "left", old_school: bool = False) -> None:
        super().__init__(
            dry_run=False,
            click_delay_s=0.0,
            old_school=old_school,
            player_side=player_side,
            hover_verify=False,
        )
        self.clicks: List[Tuple[int, int, bool]] = []
        self.moves: List[Tuple[int, int]] = []
        self.keys: List[int] = []

    def clear_events(self) -> None:
        self.clicks.clear()
        self.moves.clear()
        self.keys.clear()

    def check_kill_switch(self) -> bool:
        return False

    def _guard(self) -> None:
        return

    def _send_key(self, vk: int, hold_s: float = 0.0) -> None:
        self.keys.append(int(vk))

    def _move(self, sx: int, sy: int) -> None:
        self.moves.append((int(sx), int(sy)))

    def _click(self, sx: int, sy: int, right: bool = False) -> None:
        self.clicks.append((int(sx), int(sy), bool(right)))


# ---------------------------------------------------------------------------
# Artifact & Checkpoint Preparation Helpers (Temp Dir Only)
# ---------------------------------------------------------------------------


def export_r13_deploy_bundle_to_temp(
    payoff_json: Path,
    out_bundle_path: Path,
    *,
    min_weight: float = 1e-4,
    verify_load_cpu: bool = True,
) -> Dict[str, Any]:
    """Export the R13 `deploy_minimax` bundle via `scripts/export_deploy_bundle.py`."""
    t0 = time.perf_counter()
    bundle = export_deploy_bundle(
        payoff_json=payoff_json,
        out_path=out_bundle_path,
        weights_key="deploy_minimax",
        min_weight=min_weight,
        verify_load_cpu=verify_load_cpu,
        map_slug="offside",
        emit_warnings=False,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ver = bundle.get("verification") or {}
    return {
        "bundle_path": str(out_bundle_path),
        "export_and_verify_ms": round(elapsed_ms, 2),
        "schema": bundle.get("schema"),
        "member_names": [m["name"] for m in bundle.get("members", [])],
        "weights": dict(bundle.get("weights", {})),
        "eff_support": float(bundle.get("eff_support", 0.0)),
        "weight_drift": float(bundle.get("weight_drift", 0.0)),
        "cpu_verify_passed": bool(ver.get("verified_load_cpu", False) and ver.get("all_members_passed", False)),
    }


def build_synthetic_r14_map_summary_checkpoint(
    src_ckpt_path: Path,
    out_ckpt_path: Path,
    *,
    map_summary_dim: int = CAND_MAP_SUMMARY_DIM,
) -> Dict[str, Any]:
    """
    Warm-start a synthetic R14 `map_summary_dim=48` checkpoint from `r13_s1_gen.pt` via
    `load_cand_map_summary_state_strict_compat`, verify exact `0.00e+00` output drift at
    step 0 on CPU, and save it to `out_ckpt_path`.
    """
    t0 = time.perf_counter()
    src_ckpt = torch.load(str(src_ckpt_path), map_location="cpu", weights_only=False)
    src_sd = src_ckpt["model"] if isinstance(src_ckpt, dict) and "model" in src_ckpt else src_ckpt

    obs_dim = int(src_ckpt.get("obs_dim", V5_OBS_DIM))
    num_types = int(src_ckpt.get("num_types", V5_NUM_TYPES))
    spatial_arch = str(src_ckpt.get("spatial_arch", "oracle_ptr"))
    z_dim = int(src_ckpt.get("z_dim", 4))
    hidden = int(src_ckpt.get("hidden", 512))
    gru_dim = int(src_ckpt.get("gru_dim", 384))
    ptr_dim = int(src_ckpt.get("ptr_dim", 64))
    oracle_feat_dim = int(src_ckpt.get("oracle_feat_dim", 17))
    spatial_feat_dim = int(src_ckpt.get("spatial_feat_dim", 11))
    has_ep_locked = bool(src_ckpt.get("has_ep_locked_feature", False))

    base_model = V5DFAGruPolicy(
        obs_dim=obs_dim,
        num_types=num_types,
        spatial_arch=spatial_arch,
        z_dim=z_dim,
        hidden=hidden,
        gru_dim=gru_dim,
        ptr_dim=ptr_dim,
        oracle_feat_dim=oracle_feat_dim,
        spatial_feat_dim=spatial_feat_dim,
        has_ep_locked_feature=has_ep_locked,
        map_summary_dim=0,
    ).eval()
    base_model.load_state_dict(src_sd, strict=True)

    r14_model = V5DFAGruPolicy(
        obs_dim=obs_dim,
        num_types=num_types,
        spatial_arch=spatial_arch,
        z_dim=z_dim,
        hidden=hidden,
        gru_dim=gru_dim,
        ptr_dim=ptr_dim,
        oracle_feat_dim=oracle_feat_dim,
        spatial_feat_dim=spatial_feat_dim,
        has_ep_locked_feature=has_ep_locked,
        map_summary_dim=int(map_summary_dim),
    ).eval()
    report = load_cand_map_summary_state_strict_compat(r14_model, src_sd)

    # Verify exact 0.00e+00 warm-start drift on real offside map_summary
    offside_tbl = load_v5_oracle_table("offside", allow_build=False)
    ms_t = build_cand_map_summary(
        torch.from_numpy(offside_tbl.cand_feats).unsqueeze(0)
    ).to(dtype=torch.float32)
    gen = torch.Generator(device="cpu").manual_seed(2026)
    obs_probe = torch.randn((1, obs_dim), generator=gen, dtype=torch.float32) * 0.1
    z_probe = torch.zeros((1, z_dim), dtype=torch.float32)
    with torch.no_grad():
        hx0 = base_model.init_hidden(1, device=torch.device("cpu"), dtype=torch.float32)
        hc0 = base_model.init_critic_hidden(1, device=torch.device("cpu"), dtype=torch.float32)
        l_base, _, _ = base_model.forward_actor_step(obs_probe, hx0, z=z_probe)
        v_base, _ = base_model.forward_critic_step(obs_probe, hc0, z=z_probe)
        l_r14, _, _ = r14_model.forward_actor_step(obs_probe, hx0, z=z_probe, map_summary=ms_t)
        v_r14, _ = r14_model.forward_critic_step(obs_probe, hc0, z=z_probe, map_summary=ms_t)
        max_logit_drift = float((l_base - l_r14).abs().max().item())
        max_val_drift = float((v_base - v_r14).abs().max().item())

    if max_logit_drift != 0.0 or max_val_drift != 0.0:
        raise RuntimeError(
            f"Warm-start drift violated 0.00e+00 contract: "
            f"logit_drift={max_logit_drift:.3e}, val_drift={max_val_drift:.3e}"
        )

    payload = dict(src_ckpt)
    payload["model"] = {k: v.detach().cpu().clone() for k, v in r14_model.state_dict().items()}
    payload["map_summary_dim"] = int(map_summary_dim)
    payload["cand_map_summary_dim"] = int(map_summary_dim)
    payload["tag"] = "r14_synth_d48_warmstart"
    out_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, str(out_ckpt_path))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "ckpt_path": str(out_ckpt_path),
        "src_ckpt": str(src_ckpt_path),
        "map_summary_dim": int(map_summary_dim),
        "warm_start_mode": report.mode,
        "loaded_key_count": int(report.loaded_key_count),
        "zero_initialized_modules": list(report.zero_initialized_modules),
        "max_logit_drift": max_logit_drift,
        "max_val_drift": max_val_drift,
        "build_ms": round(elapsed_ms, 2),
    }


# ---------------------------------------------------------------------------
# Benchmark 1: Cold Oracle + Map Summary Load Latency Across All 66 Maps
# ---------------------------------------------------------------------------


def benchmark_cold_oracle_and_summary(
    map_slugs: Sequence[str] = ALL_ACTIVE_MAPS,
    *,
    data_dir: Path = DATA_DIR,
) -> Dict[str, Any]:
    """Measure cold JSON oracle load + `build_cand_map_summary` latency across all maps."""
    oracle_ms_list: List[float] = []
    summary_ms_list: List[float] = []
    combined_ms_list: List[float] = []
    per_map: Dict[str, Dict[str, Any]] = {}
    nan_count = 0
    zero_valid_pools = 0

    for slug in map_slugs:
        t0 = time.perf_counter()
        tbl = load_v5_oracle_table(slug, data_dir=data_dir, allow_build=False)
        t1 = time.perf_counter()
        cand_feats_t = torch.from_numpy(tbl.cand_feats).unsqueeze(0).to(dtype=torch.float32)
        ms_t = build_cand_map_summary(cand_feats_t)
        t2 = time.perf_counter()

        o_ms = (t1 - t0) * 1000.0
        s_ms = (t2 - t1) * 1000.0
        c_ms = (t2 - t0) * 1000.0
        oracle_ms_list.append(o_ms)
        summary_ms_list.append(s_ms)
        combined_ms_list.append(c_ms)

        ms_finite = bool(torch.isfinite(ms_t).all().item())
        feats_finite = bool(np.all(np.isfinite(tbl.cand_feats))) and bool(np.all(np.isfinite(tbl.cand_xy)))
        if (not ms_finite) or (not feats_finite) or tuple(ms_t.shape) != (1, CAND_MAP_SUMMARY_DIM):
            nan_count += 1

        valid_counts = [int(tbl.static_valid[k].sum()) for k in range(3)]
        if any(vc <= 0 for vc in valid_counts):
            zero_valid_pools += 1

        per_map[slug] = {
            "partition": classify_map_slug(slug),
            "oracle_load_ms": round(o_ms, 3),
            "map_summary_ms": round(s_ms, 3),
            "combined_ms": round(c_ms, 3),
            "valid_dart": valid_counts[0],
            "valid_farm": valid_counts[1],
            "valid_ace": valid_counts[2],
            "map_summary_l2": round(float(ms_t.norm().item()), 4),
            "finite": bool(ms_finite and feats_finite),
        }

    return {
        "maps_tested": len(map_slugs),
        "passed": (nan_count == 0 and zero_valid_pools == 0 and len(map_slugs) > 0),
        "nan_count": nan_count,
        "zero_valid_pools": zero_valid_pools,
        "oracle_load_ms": summarize_latencies_ms(oracle_ms_list),
        "map_summary_ms": summarize_latencies_ms(summary_ms_list),
        "combined_cold_load_ms": summarize_latencies_ms(combined_ms_list),
        "per_map": per_map,
    }


# ---------------------------------------------------------------------------
# Benchmark 2 & 3: Live Multi-Tick CPU Inference Across All 66 Maps
# ---------------------------------------------------------------------------


def _load_all_map_profiles(map_slugs: Sequence[str]) -> Dict[str, LiveMapProfile]:
    profiles: Dict[str, LiveMapProfile] = {}
    for slug in map_slugs:
        profiles[slug] = load_map_profile(slug, legacy_offside=False)
    return profiles


def benchmark_agent_across_maps(
    agent: V5LiveAgent,
    map_slugs: Sequence[str] = ALL_ACTIVE_MAPS,
    *,
    ticks_per_map: int = 10,
    specs: Optional[LiveGameSpecs] = None,
    map_profiles: Optional[Mapping[str, LiveMapProfile]] = None,
    budget_ms: float = DEFAULT_TICK_BUDGET_MS,
    rotate_members: bool = True,
) -> Dict[str, Any]:
    """
    Run `ticks_per_map` live-tick decisions on CPU across every map in `map_slugs`,
    measuring `set_map()` cold setup latency and steady-state single-tick inference latency.
    """
    if agent.device.type != "cpu":
        raise RuntimeError(f"Expected CPU V5LiveAgent, got device={agent.device}")

    specs_obj = specs if specs is not None else load_specs()
    rect800 = ClientRect(0, 0, 0, PLAYFIELD_SCREEN_W, PLAYFIELD_SCREEN_H, True)
    exec_l = RecordingExecutor(player_side="left")
    exec_r = RecordingExecutor(player_side="right")

    # Warm up PyTorch CPU kernels & allocator (3 unmeasured ticks on first map)
    warm_slug = map_slugs[0]
    warm_prof = (
        map_profiles[warm_slug]
        if map_profiles is not None and warm_slug in map_profiles
        else load_map_profile(warm_slug, legacy_offside=False)
    )
    agent.set_map(warm_slug)
    agent.reset_match()
    warm_tracker = LiveStateTracker(
        specs_obj, practice_mode=False, old_school=False, map_profile=warm_prof
    )
    warm_tracker.round_num = 6
    warm_tracker.cash = 1400.0
    for _ in range(3):
        agent.step_live(warm_tracker, map_profile=warm_prof, respect_wait_cadence=False)

    # Clear caches so `set_map` timings reflect true cold per-map setup
    for m in agent.members:
        m.oracle_keys_cache.clear()
        m.map_summary_cache.clear()

    set_map_ms_list: List[float] = []
    tick_ms_list: List[float] = []
    per_map_summary: Dict[str, Dict[str, Any]] = {}
    member_counts: Dict[str, int] = {}
    action_type_counts: Dict[str, int] = {}

    total_ticks = 0
    nan_count = 0
    illegal_count = 0
    oob_count = 0
    crash_count = 0
    over_budget_ticks = 0

    for map_idx, slug in enumerate(map_slugs):
        mprof = (
            map_profiles[slug]
            if map_profiles is not None and slug in map_profiles
            else load_map_profile(slug, legacy_offside=False)
        )
        t_sm0 = time.perf_counter()
        agent.set_map(slug)
        sm_ms = (time.perf_counter() - t_sm0) * 1000.0
        set_map_ms_list.append(sm_ms)

        # Deterministic rotation across all ensemble members so every member is stressed evenly
        agent.reset_match()
        if rotate_members and len(agent.members) > 1:
            agent.active_idx = map_idx % len(agent.members)
            am = agent.active_member
            agent.hx = am.model.init_hidden(1, device=agent.device, dtype=torch.float32)
            agent.hc = am.model.init_critic_hidden(1, device=agent.device, dtype=torch.float32)
        active_name = agent.active_member.name
        member_counts[active_name] = member_counts.get(active_name, 0) + 1

        # Verify map_summary is cached & finite for this map
        if not torch.isfinite(agent.map_summary).all().item():
            nan_count += 1
        if agent.active_member.map_summary_dim > 0:
            ms_mem = agent.active_member.map_summary_cache.get(slug)
            if ms_mem is None or tuple(ms_mem.shape) != (1, agent.active_member.map_summary_dim):
                crash_count += 1
            elif not torch.isfinite(ms_mem).all().item():
                nan_count += 1

        tracker = LiveStateTracker(
            specs_obj, practice_mode=False, old_school=False, map_profile=mprof
        )
        tracker.round_num = 6
        tracker.pregame_remaining_s = 0.0
        tracker.time_s = 45.0
        tracker.round_start_time_s = 40.0
        tracker.cash = 1500.0
        tracker.eco = 380.0

        map_ticks_ms: List[float] = []
        map_actions: List[str] = []
        map_ok = True

        for tick in range(ticks_per_map):
            tracker.advance_timers(0.25)
            tracker.cash += 120.0
            if tick == 4:
                tracker.round_num = 10
            elif tick == 7:
                tracker.round_num = 13

            self_ai = [
                DetectedBloon(
                    200.0,
                    200.0,
                    min(0.95, 0.08 * (tick + 1)),
                    min(15, tick + 1),
                    BLOON_KIND_LEAD if tick >= 5 else 2,
                    2.0,
                    1800.0,
                )
            ]
            self_sent = (
                [DetectedBloon(180.0, 260.0, 0.30, 4, 4, 3.0, 2400.0, camo=(tick >= 7))]
                if tick >= 5
                else []
            )
            opp_towers = [DetectedOppTower(KIND_FARM, 90.0, 90.0, path1=1, path2=0)]
            tracker.update_opp_towers(opp_towers)

            t_tk0 = time.perf_counter()
            try:
                decoded, obs_np, type_mask = agent.step_live(
                    tracker,
                    self_ai_bloons=self_ai,
                    self_sent_bloons=self_sent,
                    opp_towers=opp_towers,
                    map_profile=mprof,
                    respect_wait_cadence=False,
                    deterministic=True,
                )
                plan = agent.apply_decoded_action(decoded, tracker, map_profile=mprof)
                # Clear pending confirmation lock in synthetic benchmark so subsequent ticks can keep acting
                tracker._pending = None
            except Exception:
                crash_count += 1
                map_ok = False
                break
            tk_ms = (time.perf_counter() - t_tk0) * 1000.0

            total_ticks += 1
            map_ticks_ms.append(tk_ms)
            tick_ms_list.append(tk_ms)
            if tk_ms > budget_ms:
                over_budget_ticks += 1

            # Finite / legality / bounds verification
            if (
                obs_np.shape != (V5_OBS_DIM,)
                or not np.all(np.isfinite(obs_np))
                or not math.isfinite(decoded.value_est)
                or agent.hx is None
                or not torch.isfinite(agent.hx).all().item()
                or agent.hc is None
                or not torch.isfinite(agent.hc).all().item()
            ):
                nan_count += 1
                map_ok = False

            if not (0 <= decoded.act_type < V5_NUM_TYPES) or not bool(type_mask[decoded.act_type]):
                illegal_count += 1
                map_ok = False

            # Check canonical and 800x600 playfield bounds on any spatial action
            if decoded.tower_xy is not None:
                cx, cy = decoded.tower_xy
                if not (0.0 <= cx <= MAP_WIDTH and 0.0 <= cy <= MAP_HEIGHT):
                    oob_count += 1
                    map_ok = False
                for ex in (exec_l, exec_r):
                    sx, sy = ex._to_screen(rect800, cx, cy)
                    if not (0 <= sx <= PLAYFIELD_SCREEN_W and 0 <= sy <= PLAYFIELD_SCREEN_H):
                        oob_count += 1
                        map_ok = False

            if not isinstance(plan, dict) or "type" not in plan:
                crash_count += 1
                map_ok = False

            action_type_counts[decoded.act_name] = action_type_counts.get(decoded.act_name, 0) + 1
            map_actions.append(decoded.format_short())

        per_map_summary[slug] = {
            "partition": classify_map_slug(slug),
            "active_member": active_name,
            "set_map_ms": round(sm_ms, 3),
            "tick_p50_ms": round(float(np.percentile(map_ticks_ms, 50)), 3) if map_ticks_ms else 0.0,
            "tick_max_ms": round(float(np.max(map_ticks_ms)), 3) if map_ticks_ms else 0.0,
            "towers_placed": len(tracker.towers),
            "passed": map_ok,
            "first_action": map_actions[0] if map_actions else "",
        }

    rss_mb, peak_rss_mb = get_process_memory_mb()
    tick_stats = summarize_latencies_ms(tick_ms_list)
    passed = (
        crash_count == 0
        and nan_count == 0
        and illegal_count == 0
        and oob_count == 0
        and total_ticks == len(map_slugs) * ticks_per_map
        and tick_stats["max_ms"] < budget_ms
    )
    return {
        "maps_tested": len(map_slugs),
        "ticks_per_map": int(ticks_per_map),
        "total_ticks": int(total_ticks),
        "budget_ms": float(budget_ms),
        "over_budget_ticks": int(over_budget_ticks),
        "headroom_vs_budget_x": (
            round(float(budget_ms) / max(tick_stats["p99_ms"], 1e-6), 2)
            if tick_stats["p99_ms"] > 0.0
            else 0.0
        ),
        "passed": passed,
        "crash_count": crash_count,
        "nan_count": nan_count,
        "illegal_count": illegal_count,
        "oob_count": oob_count,
        "map_summary_dim": int(agent.active_member.map_summary_dim),
        "members_exercised": member_counts,
        "set_map_ms": summarize_latencies_ms(set_map_ms_list),
        "tick_latency_ms": tick_stats,
        "rss_mb": round(rss_mb, 2),
        "peak_rss_mb": round(peak_rss_mb, 2),
        "top_actions": sorted(action_type_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:10],
        "per_map": per_map_summary,
    }


# ---------------------------------------------------------------------------
# Benchmark 4: Exhaustive 52-Type Action-Decoding & Playfield-Bounds Audit
# ---------------------------------------------------------------------------


def _build_rich_action_coverage_tracker(
    specs: LiveGameSpecs,
    mprof: LiveMapProfile,
    oracle: V5OracleTable,
    *,
    cash: float = 20000.0,
    round_num: int = 24,
) -> Tuple[LiveStateTracker, List[Optional[TrackedTower]]]:
    """Create a rich R24 tracker with Dart (SMFC ready), Farm (Bank w/ balance), and Ace (GZ ready)."""
    tracker = LiveStateTracker(
        specs, practice_mode=False, old_school=False, map_profile=mprof
    )
    tracker.round_num = int(round_num)
    tracker.pregame_remaining_s = 0.0
    tracker.time_s = 300.0
    tracker.round_start_time_s = 290.0
    tracker.cash = float(cash)
    tracker.eco = 1200.0
    tracker.tower_boost_cd_s = 0.0
    tracker.bloon_boost_cd_s = 0.0
    tracker.target_toggle_cd_s = 0.0
    tracker.ace_path_toggle_cd_s = 0.0
    tracker.sell_cd_s = 0.0

    # Pick first valid oracle candidate per kind for realistic on-map tower positions
    def _first_xy(kind_i: int) -> Tuple[float, float]:
        idx = int(np.flatnonzero(oracle.static_valid[kind_i])[0])
        return float(oracle.cand_xy[kind_i, idx, 0]), float(oracle.cand_xy[kind_i, idx, 1])

    dx, dy = _first_xy(KIND_DART)
    fx, fy = _first_xy(KIND_FARM)
    ax, ay = _first_xy(KIND_ACE)

    # Slot 0: Dart 1-1 (upgradable on P1 & P2, targetable)
    t_dart_upg = TrackedTower(
        1, KIND_DART, dx, dy, path1=1, path2=1, total_invested=650.0, target_mode=0, obs_slot=0
    )
    # Slot 1: Dart 2-4 SMFC (ability ready, target_mode=1 so First is legal too!)
    t_dart_smfc = TrackedTower(
        2, KIND_DART, dx, dy, path1=2, path2=4, total_invested=8000.0, ability_cd=0.0, target_mode=1, obs_slot=1
    )
    # Slot 2: Farm 2-3 Bank with $1500 balance (CollectBank legal)
    t_farm_bank = TrackedTower(
        3, KIND_FARM, fx, fy, path1=2, path2=3, total_invested=5500.0, bank_balance=1500.0, obs_slot=2
    )
    # Slot 3: Ace 2-4 GZ (ability ready, ace_path=0 -> FigInf & Fig8 legal)
    t_ace_gz = TrackedTower(
        4, KIND_ACE, ax, ay, path1=2, path2=4, total_invested=16000.0, ability_cd=0.0, ace_path=0, obs_slot=3
    )
    # Slot 4: Ace 0-0 (ace_path=1 -> Circle legal)
    t_ace_alt = TrackedTower(
        5, KIND_ACE, ax, ay, path1=0, path2=0, total_invested=900.0, ace_path=1, obs_slot=4
    )
    tracker.towers = [t_dart_upg, t_dart_smfc, t_farm_bank, t_ace_gz, t_ace_alt]
    tracker._next_tower_id = 6
    slots = sync_stable_tower_slots(tracker.towers)
    return tracker, slots


def verify_52_action_decoding_all_maps(
    agent: V5LiveAgent,
    map_slugs: Sequence[str] = ALL_ACTIVE_MAPS,
    *,
    specs: Optional[LiveGameSpecs] = None,
    map_profiles: Optional[Mapping[str, LiveMapProfile]] = None,
) -> Dict[str, Any]:
    """
    Exhaustively verify decoding, optimistic application, and `LiveExecutor.execute_plan`
    click bounds (`[0, 800]x[0, 600]` screen playfield + `[0, 480]x[0, 640]` canonical pitch)
    across ALL 52 V5 action types AND every valid `oracle_ptr` candidate on all 66 maps.
    """
    specs_obj = specs if specs is not None else load_specs()
    rect800 = ClientRect(0, 0, 0, PLAYFIELD_SCREEN_W, PLAYFIELD_SCREEN_H, True)
    exec_l = RecordingExecutor(player_side="left")
    exec_r = RecordingExecutor(player_side="right")

    types_covered = set()
    plan_types_seen = set()
    total_decodes = 0
    total_executor_clicks = 0
    total_oracle_cands_checked = 0
    crash_count = 0
    oob_click_count = 0
    oob_canonical_count = 0
    nan_count = 0
    edge_case_notes: List[str] = []

    orig_sleep = executor_mod.time.sleep
    executor_mod.time.sleep = lambda _s: None
    try:
        prev_disable_override = agent._override_disable_reserve
        try:
            for slug in map_slugs:
                mprof = (
                    map_profiles[slug]
                    if map_profiles is not None and slug in map_profiles
                    else load_map_profile(slug, legacy_offside=False)
                )
                oracle = load_v5_oracle_table(slug, data_dir=agent.data_dir, allow_build=False)
                agent.oracle_table = oracle
                agent.map_slug = oracle.map_slug or slug

                # Part A: Check ALL valid oracle_ptr placement candidates (kinds 0, 1, 2 x up to 128)
                for kind_i in range(3):
                    act_t = 3 + kind_i
                    valid_idxs = np.flatnonzero(oracle.static_valid[kind_i])
                    for c_idx in valid_idxs:
                        dec_c = agent.decode_action(
                            act_type=act_t,
                            oracle_cand_idx=int(c_idx),
                            map_profile=mprof,
                        )
                        total_oracle_cands_checked += 1
                        if dec_c.tower_xy is None:
                            crash_count += 1
                            continue
                        cx, cy = dec_c.tower_xy
                        if not (math.isfinite(cx) and math.isfinite(cy)):
                            nan_count += 1
                            continue
                        if not (0.0 <= cx <= MAP_WIDTH and 0.0 <= cy <= MAP_HEIGHT):
                            oob_canonical_count += 1
                        for ex in (exec_l, exec_r):
                            sx, sy = ex._to_screen(rect800, cx, cy)
                            if not (0 <= sx <= PLAYFIELD_SCREEN_W and 0 <= sy <= PLAYFIELD_SCREEN_H):
                                oob_click_count += 1

                # Part B: Exhaustively decode + apply + execute_plan for ALL 52 action types (0..51)
                for act_t in range(V5_NUM_TYPES):
                    # Choose appropriate round/cash so the action is genuinely legal
                    if V5_SEND_TYPE_START <= act_t < V5_SEND_TYPE_START + V5_NUM_SENDS:
                        s_idx = act_t - V5_SEND_TYPE_START
                        s_spec = specs_obj.all_sends[s_idx]
                        r_num = max(2, int(s_spec.unlock_round))
                        cash_val = max(20000.0, float(s_spec.cost) + 100.0)
                    elif act_t in (18, 19, 20, 21, 22):
                        r_num = 6
                        cash_val = 50.0  # Unaffordable so Reserve actions are legal
                    else:
                        r_num = 24
                        cash_val = 20000.0

                    tracker, slots = _build_rich_action_coverage_tracker(
                        specs_obj, mprof, oracle, cash=cash_val, round_num=r_num
                    )
                    use_reserve = act_t in (18, 19, 20, 21, 22, 23)
                    agent._override_disable_reserve = (not use_reserve)
                    agent.reserved_intent = (
                        V5ReserveIntent(kind="place", tower_kind=KIND_DART)
                        if act_t == 23
                        else None
                    )

                    # Verify mask marks this action legal under its valid preconditions
                    tmask, pmask, cmask = build_v5_live_masks(
                        tracker,
                        oracle,
                        allow_sends=True,
                        disable_reserve=(not use_reserve),
                        reserved_intent=agent.reserved_intent,
                        slot_towers=slots,
                    )
                    if not bool(tmask[act_t]):
                        # If all candidates for PlaceDart/Farm/Ace overlapped the 5 starter towers, clear starter towers
                        if act_t in (3, 4, 5):
                            tracker.towers = []
                            slots = sync_stable_tower_slots(tracker.towers)
                            tmask, pmask, cmask = build_v5_live_masks(
                                tracker,
                                oracle,
                                allow_sends=True,
                                disable_reserve=True,
                                slot_towers=slots,
                            )
                    if not bool(tmask[act_t]):
                        crash_count += 1
                        edge_case_notes.append(
                            f"Action {act_t} ({V5_ACTION_NAMES[act_t]}) unexpectedly masked on {slug}"
                        )
                        continue

                    ptr_slot: Optional[int] = None
                    cand_idx: Optional[int] = None
                    if act_t in (3, 4, 5):
                        legal_c = np.flatnonzero(cmask[act_t - 3])
                        cand_idx = int(legal_c[0])
                    elif 6 <= act_t <= 19:
                        legal_s = np.flatnonzero(pmask[act_t - 6])
                        ptr_slot = int(legal_s[0])

                    # For Ability (16), exercise BOTH Dart SMFC (slot 1) and Ace GZ (slot 3)
                    slots_to_test = [1, 3] if act_t == 16 else [ptr_slot]
                    for s_pick in slots_to_test:
                        try:
                            dec = agent.decode_action(
                                act_type=act_t,
                                ptr_slot=s_pick,
                                oracle_cand_idx=cand_idx,
                                slot_towers=slots,
                                map_profile=mprof,
                                value_est=0.5,
                            )
                            # Re-create fresh tracker per sub-case for clean apply_decoded_action
                            t_run, _ = _build_rich_action_coverage_tracker(
                                specs_obj, mprof, oracle, cash=cash_val, round_num=r_num
                            )
                            if act_t in (3, 4, 5) and len(tracker.towers) == 0:
                                t_run.towers = []
                            plan = agent.apply_decoded_action(dec, t_run, map_profile=mprof)
                            plan_types_seen.add(str(plan.get("type", "")))
                            total_decodes += 1

                            if dec.tower_xy is not None:
                                cx, cy = dec.tower_xy
                                if not (math.isfinite(cx) and math.isfinite(cy)):
                                    nan_count += 1
                                elif not (0.0 <= cx <= MAP_WIDTH and 0.0 <= cy <= MAP_HEIGHT):
                                    oob_canonical_count += 1

                            for ex in (exec_l, exec_r):
                                ex.clear_events()
                                ex.execute_plan(plan, rect800)
                                for sx, sy, _is_r in ex.clicks:
                                    total_executor_clicks += 1
                                    if not (0 <= sx <= PLAYFIELD_SCREEN_W and 0 <= sy <= PLAYFIELD_SCREEN_H):
                                        oob_click_count += 1
                                for mx, my in ex.moves:
                                    if not (0 <= mx <= PLAYFIELD_SCREEN_W and 0 <= my <= PLAYFIELD_SCREEN_H):
                                        oob_click_count += 1
                        except Exception as exc:
                            crash_count += 1
                            edge_case_notes.append(
                                f"Crash on {slug} act={act_t} ({V5_ACTION_NAMES[act_t]}): {exc}"
                            )
                    types_covered.add(act_t)
        finally:
            agent._override_disable_reserve = prev_disable_override
            agent.reserved_intent = None
    finally:
        executor_mod.time.sleep = orig_sleep

    missing_types = sorted(set(range(V5_NUM_TYPES)) - types_covered)
    passed = (
        len(types_covered) == V5_NUM_TYPES
        and crash_count == 0
        and oob_click_count == 0
        and oob_canonical_count == 0
        and nan_count == 0
    )
    return {
        "maps_tested": len(map_slugs),
        "action_types_covered": len(types_covered),
        "action_types_total": V5_NUM_TYPES,
        "missing_action_types": missing_types,
        "plan_types_exercised": sorted(plan_types_seen),
        "total_action_decodes": total_decodes,
        "total_oracle_candidates_checked": total_oracle_cands_checked,
        "total_executor_clicks_verified": total_executor_clicks,
        "playfield_bounds": f"[0, {PLAYFIELD_SCREEN_W}]x[0, {PLAYFIELD_SCREEN_H}]",
        "canonical_bounds": f"[0, {int(MAP_WIDTH)}]x[0, {int(MAP_HEIGHT)}]",
        "crash_count": crash_count,
        "oob_click_count": oob_click_count,
        "oob_canonical_count": oob_canonical_count,
        "nan_count": nan_count,
        "passed": passed,
        "notes": edge_case_notes[:20],
    }


# ---------------------------------------------------------------------------
# Benchmark 5: End-to-End Offline Dry-Run via `btdb_live/run_live.py`
# ---------------------------------------------------------------------------


def run_offline_dry_run_check(
    bundle_path: Path,
    offline_frame: Path = DEFAULT_OFFLINE_FRAME,
) -> Dict[str, Any]:
    """Run `btdb_live.run_live --offline ... --dry-run --cpu` with the exported R13 bundle."""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["RAYON_NUM_THREADS"] = "4"

    cmd = [
        sys.executable,
        "-m",
        "btdb_live.run_live",
        "--arch",
        "v5",
        "--v5-ensemble-json",
        str(bundle_path),
        "--offline",
        str(offline_frame),
        "--dry-run",
        "--cpu",
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(PROJECT_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    wall_ms = (time.perf_counter() - t0) * 1000.0
    stdout = proc.stdout or ""
    stderr = proc.stderr or ""

    # Parse key telemetry from stdout
    step_match = re.search(
        r"\[step\s+0000.*?Act=(\S+)\s+V=([+-]?\d+\.\d+)\s+\((\d+)\+(\d+)\+(\d+\.\d+)ms\)",
        stdout,
    )
    map_match = re.search(r"Auto-detected map='([^']+)' \(corr=([0-9.]+), side=(\w+)", stdout)
    arch_match = re.search(r"Arch=v5-OraclePtr\(([^)]+)\)", stdout)

    passed = (proc.returncode == 0) and (step_match is not None)
    return {
        "passed": passed,
        "returncode": int(proc.returncode),
        "wall_ms": round(wall_ms, 2),
        "active_member": arch_match.group(1) if arch_match else "",
        "auto_detected_map": map_match.group(1) if map_match else "",
        "auto_detect_corr": float(map_match.group(2)) if map_match else 0.0,
        "detected_side": map_match.group(3) if map_match else "",
        "action": step_match.group(1) if step_match else "",
        "value_est": float(step_match.group(2)) if step_match else 0.0,
        "ocr_ms": float(step_match.group(3)) if step_match else 0.0,
        "vision_ms": float(step_match.group(4)) if step_match else 0.0,
        "nn_ms": float(step_match.group(5)) if step_match else 0.0,
        "stdout_lines": [ln for ln in stdout.splitlines() if ln.strip()],
        "stderr_tail": stderr.splitlines()[-5:] if stderr else [],
    }


# ---------------------------------------------------------------------------
# Full Readiness Suite Orchestrator & CLI
# ---------------------------------------------------------------------------


def run_full_readiness_benchmark(
    *,
    payoff_json: Path = DEFAULT_PAYOFF_JSON,
    warmstart_ckpt: Path = DEFAULT_WARMSTART_CKPT,
    offline_frame: Path = DEFAULT_OFFLINE_FRAME,
    map_slugs: Sequence[str] = ALL_ACTIVE_MAPS,
    ticks_per_map: int = 10,
    budget_ms: float = DEFAULT_TICK_BUDGET_MS,
    run_offline_check: bool = True,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Run all 5 live-readiness benchmark stages strictly on CPU in a temporary workspace."""
    t_all0 = time.perf_counter()
    specs = load_specs()
    map_profiles = _load_all_map_profiles(map_slugs)

    # 1. Cold oracle + cand_map_summary benchmark
    cold_res = benchmark_cold_oracle_and_summary(map_slugs=map_slugs)

    with tempfile.TemporaryDirectory(prefix="btdb_live_readiness_") as td:
        tmp_dir = Path(td)
        bundle_path = tmp_dir / "r13_post_main_deploy_minimax_bundle.json"
        r14_ckpt_path = tmp_dir / "r14_synth_d48_from_r13_s1_gen.pt"

        # 2. Export R13 deploy_minimax bundle & benchmark across all 66 maps
        export_info = export_r13_deploy_bundle_to_temp(
            payoff_json, bundle_path, min_weight=1e-4, verify_load_cpu=True
        )
        t_load_r13 = time.perf_counter()
        agent_r13 = V5LiveAgent(
            ensemble_json=bundle_path,
            map_slug=map_slugs[0],
            device="cpu",
            deterministic=True,
            seed=seed,
            specs=specs,
        )
        r13_init_ms = (time.perf_counter() - t_load_r13) * 1000.0
        r13_bench = benchmark_agent_across_maps(
            agent_r13,
            map_slugs=map_slugs,
            ticks_per_map=ticks_per_map,
            specs=specs,
            map_profiles=map_profiles,
            budget_ms=budget_ms,
            rotate_members=True,
        )
        r13_bench["agent_init_ms"] = round(r13_init_ms, 2)

        # 3. Build synthetic R14 D_map=48 checkpoint via load_cand_map_summary_state_strict_compat & benchmark
        r14_build_info = build_synthetic_r14_map_summary_checkpoint(
            warmstart_ckpt, r14_ckpt_path, map_summary_dim=CAND_MAP_SUMMARY_DIM
        )
        t_load_r14 = time.perf_counter()
        agent_r14 = V5LiveAgent(
            ckpt_path=r14_ckpt_path,
            map_slug=map_slugs[0],
            device="cpu",
            deterministic=True,
            seed=seed,
            specs=specs,
        )
        r14_init_ms = (time.perf_counter() - t_load_r14) * 1000.0
        r14_bench = benchmark_agent_across_maps(
            agent_r14,
            map_slugs=map_slugs,
            ticks_per_map=ticks_per_map,
            specs=specs,
            map_profiles=map_profiles,
            budget_ms=budget_ms,
            rotate_members=False,
        )
        r14_bench["agent_init_ms"] = round(r14_init_ms, 2)

        # 4. Exhaustive 52-type action-decoding & playfield-bounds verification across all 66 maps
        action_audit = verify_52_action_decoding_all_maps(
            agent_r13,
            map_slugs=map_slugs,
            specs=specs,
            map_profiles=map_profiles,
        )

        # 5. End-to-end offline dry-run check via btdb_live/run_live.py
        offline_res: Optional[Dict[str, Any]] = None
        if run_offline_check:
            offline_res = run_offline_dry_run_check(bundle_path, offline_frame=offline_frame)

    rss_mb, peak_rss_mb = get_process_memory_mb()
    total_wall_s = time.perf_counter() - t_all0

    all_passed = bool(
        cold_res["passed"]
        and export_info["cpu_verify_passed"]
        and r13_bench["passed"]
        and r14_bench["passed"]
        and action_audit["passed"]
        and (offline_res is None or offline_res["passed"])
    )

    return {
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "device": "cpu",
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "rayon_num_threads": os.environ.get("RAYON_NUM_THREADS", ""),
        "torch_num_threads": int(torch.get_num_threads()),
        "maps_count": len(map_slugs),
        "ticks_per_map": int(ticks_per_map),
        "tick_budget_ms": float(budget_ms),
        "total_wall_s": round(total_wall_s, 2),
        "process_memory_mb": {
            "final_rss_mb": round(rss_mb, 2),
            "peak_rss_mb": round(peak_rss_mb, 2),
        },
        "all_passed": all_passed,
        "cold_oracle_and_summary": cold_res,
        "r13_deploy_bundle_export": export_info,
        "r13_deploy_minimax_bench": r13_bench,
        "r14_d48_warmstart_build": r14_build_info,
        "r14_d48_bench": r14_bench,
        "action_decoding_audit": action_audit,
        "offline_dry_run": offline_res,
    }


def _print_summary(res: Mapping[str, Any]) -> None:
    cold = res["cold_oracle_and_summary"]
    r13 = res["r13_deploy_minimax_bench"]
    r14 = res["r14_d48_bench"]
    act = res["action_decoding_audit"]
    off = res["offline_dry_run"]
    mem = res["process_memory_mb"]

    print(
        f"[btdb_live.benchmark_readiness] ALL_PASSED={res['all_passed']} | "
        f"device=cpu | maps={res['maps_count']} | ticks/map={res['ticks_per_map']} | "
        f"budget={res['tick_budget_ms']:.0f}ms | wall={res['total_wall_s']:.2f}s | "
        f"RSS={mem['final_rss_mb']:.1f}MB (peak={mem['peak_rss_mb']:.1f}MB)"
    )
    print(
        f"  1. Cold Oracle + MapSummary ({cold['maps_tested']} maps): "
        f"oracle p50={cold['oracle_load_ms']['p50_ms']:.2f}ms p95={cold['oracle_load_ms']['p95_ms']:.2f}ms max={cold['oracle_load_ms']['max_ms']:.2f}ms | "
        f"summary p50={cold['map_summary_ms']['p50_ms']:.2f}ms max={cold['map_summary_ms']['max_ms']:.2f}ms | "
        f"combined p50={cold['combined_cold_load_ms']['p50_ms']:.2f}ms p95={cold['combined_cold_load_ms']['p95_ms']:.2f}ms max={cold['combined_cold_load_ms']['max_ms']:.2f}ms | "
        f"PASS={cold['passed']}"
    )
    print(
        f"  2. R13 deploy_minimax (3 members, {r13['total_ticks']} ticks): "
        f"tick p50={r13['tick_latency_ms']['p50_ms']:.2f}ms p95={r13['tick_latency_ms']['p95_ms']:.2f}ms "
        f"p99={r13['tick_latency_ms']['p99_ms']:.2f}ms max={r13['tick_latency_ms']['max_ms']:.2f}ms "
        f"({r13['headroom_vs_budget_x']:.1f}x headroom vs {r13['budget_ms']:.0f}ms) | "
        f"set_map p50={r13['set_map_ms']['p50_ms']:.2f}ms max={r13['set_map_ms']['max_ms']:.2f}ms | "
        f"crashes={r13['crash_count']} nans={r13['nan_count']} oob={r13['oob_count']} | PASS={r13['passed']}"
    )
    print(
        f"  3. R14 D_map=48 warmstart ({r14['total_ticks']} ticks, drift={res['r14_d48_warmstart_build']['max_logit_drift']:.2e}): "
        f"tick p50={r14['tick_latency_ms']['p50_ms']:.2f}ms p95={r14['tick_latency_ms']['p95_ms']:.2f}ms "
        f"p99={r14['tick_latency_ms']['p99_ms']:.2f}ms max={r14['tick_latency_ms']['max_ms']:.2f}ms "
        f"({r14['headroom_vs_budget_x']:.1f}x headroom vs {r14['budget_ms']:.0f}ms) | "
        f"set_map p50={r14['set_map_ms']['p50_ms']:.2f}ms max={r14['set_map_ms']['max_ms']:.2f}ms | "
        f"crashes={r14['crash_count']} nans={r14['nan_count']} oob={r14['oob_count']} | PASS={r14['passed']}"
    )
    print(
        f"  4. 52-Action Decode & Bounds Audit ({act['maps_tested']} maps): "
        f"types={act['action_types_covered']}/{act['action_types_total']} | "
        f"decodes={act['total_action_decodes']} | oracle_cands={act['total_oracle_candidates_checked']} | "
        f"clicks_verified={act['total_executor_clicks_verified']} | "
        f"crashes={act['crash_count']} oob_clicks={act['oob_click_count']} oob_can={act['oob_canonical_count']} "
        f"nans={act['nan_count']} | PASS={act['passed']}"
    )
    if off is not None:
        print(
            f"  5. Offline Dry-Run (run_live.py): PASS={off['passed']} | "
            f"member={off['active_member']} | map={off['auto_detected_map']}(corr={off['auto_detect_corr']:.3f}) | "
            f"act={off['action']} V={off['value_est']:+.3f} "
            f"(OCR={off['ocr_ms']:.0f}ms + Vis={off['vision_ms']:.0f}ms + NN={off['nn_ms']:.1f}ms, wall={off['wall_ms']:.0f}ms)"
        )


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="CPU-Only 66-Map btdb_live Latency, Action-Decoding & Readiness Stress Benchmark"
    )
    ap.add_argument(
        "--payoff-json",
        type=str,
        default=str(DEFAULT_PAYOFF_JSON),
        help="Path to R13 deploy_minimax payoff JSON",
    )
    ap.add_argument(
        "--warmstart-src",
        type=str,
        default=str(DEFAULT_WARMSTART_CKPT),
        help="Path to source checkpoint for synthetic R14 D_map=48 warm-start",
    )
    ap.add_argument(
        "--offline-frame",
        type=str,
        default=str(DEFAULT_OFFLINE_FRAME),
        help="Path to offline calibration frame PNG for run_live.py --dry-run check",
    )
    ap.add_argument(
        "--maps",
        type=str,
        default="all",
        help="'all' for all 66 active maps, or comma-separated map slugs",
    )
    ap.add_argument(
        "--ticks-per-map",
        type=int,
        default=10,
        help="Number of live ticks per map (default: 10)",
    )
    ap.add_argument(
        "--budget-ms",
        type=float,
        default=DEFAULT_TICK_BUDGET_MS,
        help="Live decision tick latency budget in ms (default: 300.0)",
    )
    ap.add_argument(
        "--skip-offline-dry-run",
        action="store_true",
        help="Skip spawning btdb_live.run_live subprocess",
    )
    ap.add_argument("--seed", type=int, default=2026, help="Deterministic RNG seed")
    ap.add_argument("--out-json", type=str, default="", help="Optional path to write full JSON report")
    args = ap.parse_args(argv)

    if args.maps.strip().lower() == "all":
        map_slugs = list(ALL_ACTIVE_MAPS)
    else:
        map_slugs = [s.strip() for s in args.maps.split(",") if s.strip()]

    res = run_full_readiness_benchmark(
        payoff_json=Path(args.payoff_json),
        warmstart_ckpt=Path(args.warmstart_src),
        offline_frame=Path(args.offline_frame),
        map_slugs=map_slugs,
        ticks_per_map=int(args.ticks_per_map),
        budget_ms=float(args.budget_ms),
        run_offline_check=(not args.skip_offline_dry_run),
        seed=int(args.seed),
    )
    _print_summary(res)

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"[btdb_live.benchmark_readiness] Wrote JSON report -> {out_p}")

    return 0 if res["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
