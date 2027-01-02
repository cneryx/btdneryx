"""
Live BTDB1 Offside DFA Practice / Consenting Private-Battle AI Driver & Dry-Run Advisor.

Usage:
  # 1. Offline verification on a recorded screenshot or video (zero game window needed):
  .venv/Scripts/python.exe -m btdb_live.run_live --offline calibration/offside_live_frame.png --save-overlay logs/live_debug_overlay.png

  # 2. Live read-only advisor mode on BTDB1 Practice Mode (recommended first live test!):
  .venv/Scripts/python.exe -m btdb_live.run_live --mode practice --dry-run

  # 3. Live Practice Mode driver (controls mouse/hotkeys; press F9 or slam mouse to top-left corner to STOP!):
  .venv/Scripts/python.exe -m btdb_live.run_live --mode practice --live

  # 4. Consenting Private Friend Battle (enables all 63 actions including sends & right-half opponent vision):
  .venv/Scripts/python.exe -m btdb_live.run_live --mode private --live
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import inspect
from pathlib import Path
import sys
import time
from typing import Optional, Sequence

import cv2
import numpy as np
import torch

# Ensure repo root is importable (also supports direct `python btdb_live/run_live.py` execution)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if __package__ in (None, ""):
    __package__ = "btdb_live"

from rl.train_ppo import OffsideDFAGruPolicy, UniversalDFAGruPolicy, V3_OBS_DIM

from .bloon_tracker import TemporalBloonTracker, load_bloon_physics
from .capture import OfflineFrameSource, WindowCapture
from .config import DECISION_DT, NUM_ACTIONS, OBS_DIM, V5_DECISION_DT, action_name, load_specs
from .executor import KillSwitchTriggered, LiveExecutor
from .frame_snapshotter import AsyncFrameSnapshotter, resolve_snapshot_every_s
from .map_loader import auto_detect_map, detect_player_side, load_map_profile
from .match_logger import DEFAULT_MATCH_LOG_DIR, MatchTelemetryLogger, _sanitize_slug, resolve_match_log_dir
from .state_tracker import KIND_FARM, LiveStateTracker
from .v5_adapter import V5LiveAgent
from .vision import OffsideVision, build_bloon_hist, split_ai_vs_sent_bloons


DEFAULT_V5_RELEASE_ROUTER = PROJECT_ROOT / "logs" / "portfolio_v1" / "deploy_router_portfolio_v1.json"
DEFAULT_V5_RELEASE_CKPT = PROJECT_ROOT / "checkpoints_phase2_v4" / "main_s16_search_v4.pt"


def _default_v5_release(
    *,
    router_path: Path = DEFAULT_V5_RELEASE_ROUTER,
    ckpt_path: Path = DEFAULT_V5_RELEASE_CKPT,
) -> Optional[tuple[str, Path]]:
    """Return preferred V5 release entry point: `('router', path)` or `('ckpt', path)` if present."""
    if router_path.exists():
        return ("router", router_path)
    if ckpt_path.exists():
        return ("ckpt", ckpt_path)
    return None


def _default_checkpoint(old_school: bool = False, arch: str = "auto") -> Path:
    if (not old_school) and arch in ("auto", "v5"):
        rel = _default_v5_release()
        if rel is not None:
            return rel[1]
    candidates = []
    if old_school:
        candidates.append(PROJECT_ROOT / "checkpoints_archive" / "v2_oldschool_c5.pt")
        candidates.append(PROJECT_ROOT / "checkpoints_archive" / "v2_oldschool_c3.pt")
        candidates.append(PROJECT_ROOT / "checkpoints_archive" / "v2_oldschool_1b.pt")
        candidates.append(PROJECT_ROOT / "checkpoints_archive" / "cycle36_oldschool_nobounce.pt")
        candidates.append(PROJECT_ROOT / "checkpoints_archive" / "cycle35_oldschool_sim2real.pt")
    candidates.extend([
        PROJECT_ROOT / "checkpoints_archive" / "v2_boosts_768_c25.pt",
        PROJECT_ROOT / "checkpoints_archive" / "v2_boosts_768_c24.pt",
        PROJECT_ROOT / "checkpoints_archive" / "v2_boosts_768_c23.pt",
        PROJECT_ROOT / "checkpoints_archive" / "v2_boosts_768_c22.pt",
        PROJECT_ROOT / "checkpoints_archive" / "v2_boosts_768_c21.pt",
        PROJECT_ROOT / "checkpoints_archive" / "v2_boosts_768_c20.pt",
        PROJECT_ROOT / "checkpoints_archive" / "v2_boosts_768_c19.pt",
        PROJECT_ROOT / "checkpoints_archive" / "v2_boosts_768_c18.pt",
        PROJECT_ROOT / "checkpoints_archive" / "v2_boosts_768_c17.pt",
        PROJECT_ROOT / "checkpoints_archive" / "v2_boosts_768_c16.pt",
        PROJECT_ROOT / "checkpoints_archive" / "v2_boosts_768_c15.pt",
        PROJECT_ROOT / "checkpoints_archive" / "v2_boosts_768_c14.pt",
        PROJECT_ROOT / "checkpoints_archive" / "v2_boosts_768_c13.pt",
        PROJECT_ROOT / "checkpoints_archive" / "v2_boosts_768_c12.pt",
        PROJECT_ROOT / "checkpoints_archive" / "v2_boosts_768_c11.pt",
        PROJECT_ROOT / "checkpoints_archive" / "v2_boosts_768_c10.pt",
        PROJECT_ROOT / "checkpoints_archive" / "v2_boosts_768_c9.pt",
        PROJECT_ROOT / "checkpoints_archive" / "v2_boosts_768_c8.pt",
        PROJECT_ROOT / "checkpoints_archive" / "v2_boosts_768_c7.pt",
        PROJECT_ROOT / "checkpoints_archive" / "v2_boosts_768_c6.pt",
        PROJECT_ROOT / "checkpoints_archive" / "v2_boosts_768_c5.pt",
        PROJECT_ROOT / "checkpoints_archive" / "v2_boosts_768_c4.pt",
        PROJECT_ROOT / "checkpoints_archive" / "v2_boosts_768_c3.pt",
        PROJECT_ROOT / "checkpoints_archive" / "v2_boosts_768_c2.pt",
        PROJECT_ROOT / "checkpoints_archive" / "cycle34_sim2real_600m.pt",
        PROJECT_ROOT / "checkpoints" / "latest_gru.pt",
        PROJECT_ROOT / "checkpoints_archive" / "cycle33_puresp_u134000.pt",
    ])
    for p in candidates:
        if p.exists():
            return p
    return candidates[-1]


def load_policy(ckpt_path: Path, device: torch.device):
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    hidden = int(state_dict["encoder.0.weight"].shape[0])
    obs_dim = int(state_dict["encoder.0.weight"].shape[1])
    gru_dim = int(state_dict["head_norm.weight"].shape[0])
    is_v3 = ("zone_query.weight" in state_dict) or (obs_dim >= V3_OBS_DIM)
    if is_v3:
        policy = UniversalDFAGruPolicy(obs_dim, NUM_ACTIONS, hidden=hidden, gru_dim=gru_dim).to(device)
    else:
        policy = OffsideDFAGruPolicy(obs_dim, NUM_ACTIONS, hidden=hidden, gru_dim=gru_dim).to(device)
    policy.load_state_dict(state_dict)
    policy.eval()
    return policy, is_v3


class MapDetectionGuard:
    """
    Safety gate for `--map auto` live control:
      - While `map_confirmed` is False, live mouse/hotkey execution MUST NOT fire (`allow_live_clicks == False`).
      - Explicit `--map <slug>` starts with `map_confirmed=True` immediately.
      - After `max_attempts` failed foreground detection frames under live control (`not dry_run` and `not offline`),
        signals `should_abort=True` rather than silently falling back to Offside coordinates on an unknown map!
    """

    def __init__(
        self,
        *,
        explicit_map: bool,
        dry_run: bool,
        offline: bool = False,
        max_attempts: int = 20,
    ) -> None:
        self.explicit_map = bool(explicit_map)
        self.dry_run = bool(dry_run)
        self.offline = bool(offline)
        self.max_attempts = max(1, int(max_attempts))
        self.map_confirmed: bool = bool(explicit_map)
        self.attempts: int = 0
        self.aborted: bool = False
        self.detected_slug: Optional[str] = None
        self.detected_score: float = 0.0

    @property
    def allow_live_clicks(self) -> bool:
        return (not self.dry_run) and (not self.offline) and self.map_confirmed and (not self.aborted)

    def record_success(self, slug: str, score: float) -> None:
        self.map_confirmed = True
        self.detected_slug = str(slug)
        self.detected_score = float(score)

    def record_failure(self) -> bool:
        """Record a failed map-detection frame. Returns True iff live control must abort cleanly."""
        self.attempts += 1
        if self.attempts >= self.max_attempts:
            if (not self.dry_run) and (not self.offline):
                self.aborted = True
                return True
        return False


def sync_executor_map_context(
    executor: LiveExecutor,
    map_profile,
    *,
    clean_bg_bgr: Optional[np.ndarray],
    player_side: str,
) -> None:
    """
    Sync `executor.set_map_context(...)` with `map_profile`, clean background, and `player_side`
    so `executor._bg_pad` is ALWAYS populated immediately on map confirmation (even starting on R1+).

    Signature-safe across both legacy `set_map_context(map_slug: str, ...)` and Track-A2
    `set_map_context(map_profile, ...)` / `map_profile=` signatures.
    """
    fn = executor.set_map_context
    slug = str(getattr(map_profile, "slug", map_profile))
    try:
        sig = inspect.signature(fn)
        params = list(sig.parameters.values())
        first = params[0] if params else None
        first_name = first.name if first is not None else "map_slug"
        first_ann = str(first.annotation) if (first is not None and first.annotation is not inspect.Parameter.empty) else ""
        if "map_profile" in sig.parameters and first_name != "map_profile":
            fn(slug, clean_bg_bgr=clean_bg_bgr, player_side=player_side, map_profile=map_profile)
            return
        if ("profile" in first_name) or (first_name != "map_slug") or (first_ann not in ("str", "<class 'str'>")):
            fn(map_profile, clean_bg_bgr=clean_bg_bgr, player_side=player_side)
            return
    except (TypeError, ValueError):
        pass
    fn(slug, clean_bg_bgr=clean_bg_bgr, player_side=player_side)


def maybe_calibrate_live_background(
    vision: OffsideVision,
    executor: LiveExecutor,
    map_profile,
    *,
    left_pitch: np.ndarray,
    right_pitch: Optional[np.ndarray],
    in_pregame: bool,
    n_own_towers: int,
    is_foreground_or_offline: bool,
    player_side: str,
    map_confirmed: bool = True,
) -> bool:
    """
    Run live background calibration on the first clean foreground frame whenever
    `not vision._bg_calibrated_live` and `n_own_towers == 0` (works both in Pregame and when
    starting on Round 1+ by passing `mask_track=(not in_pregame)` when supported).

    Immediately refreshes `executor.set_map_context(...)` with the calibrated `vision.ref_bgr`.
    """
    if (not is_foreground_or_offline) or (not map_confirmed):
        return False
    if bool(getattr(vision, "_bg_calibrated_live", False)) or int(n_own_towers) != 0:
        return False

    mask_track = not bool(in_pregame)
    fn = vision.calibrate_background
    used_mask_kw = False
    try:
        params = inspect.signature(fn).parameters
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        if has_varkw or "mask_track" in params:
            fn(left_pitch, right_pitch_mirrored_bgr=right_pitch, mask_track=mask_track)
            used_mask_kw = True
        else:
            fn(left_pitch, right_pitch_mirrored_bgr=right_pitch)
    except TypeError:
        if used_mask_kw:
            fn(left_pitch, right_pitch_mirrored_bgr=right_pitch)
        else:
            raise

    sync_executor_map_context(
        executor,
        map_profile,
        clean_bg_bgr=vision.ref_bgr,
        player_side=player_side,
    )
    return True


def call_confirm_pending_placement_visual(
    tracker: LiveStateTracker,
    left_pitch: np.ndarray,
    vision: OffsideVision,
    *,
    current_cash: Optional[float],
) -> Optional[str]:
    """
    Signature-safe Track-A3 hook for `tracker.confirm_pending_placement_visual(...)`, passing
    `bg_calibrated_live` and `current_cash` whenever accepted by the tracker.
    """
    fn = tracker.confirm_pending_placement_visual
    kwargs: dict = {"track_mask": vision.track_mask}
    try:
        params = inspect.signature(fn).parameters
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        if has_varkw or "bg_calibrated_live" in params:
            kwargs["bg_calibrated_live"] = bool(getattr(vision, "_bg_calibrated_live", False))
        if has_varkw or "current_cash" in params:
            kwargs["current_cash"] = current_cash
    except (TypeError, ValueError):
        pass
    try:
        return fn(left_pitch, vision.ref_f32, **kwargs)
    except TypeError:
        return fn(left_pitch, vision.ref_f32, track_mask=vision.track_mask)


def call_place_farmer(
    executor: LiveExecutor,
    rect,
    fx: float,
    fy: float,
    *,
    cap_sct=None,
) -> bool:
    """Signature-safe Track-B2 hook calling `executor.place_farmer(...)` if implemented."""
    fn = getattr(executor, "place_farmer", None)
    if not callable(fn):
        return False
    try:
        params = inspect.signature(fn).parameters
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        if has_varkw or "cap_sct" in params:
            return bool(fn(rect, float(fx), float(fy), cap_sct=cap_sct))
        return bool(fn(rect, float(fx), float(fy)))
    except TypeError:
        try:
            return bool(fn(rect, float(fx), float(fy)))
        except TypeError:
            return False


def call_maybe_sweep_bananas(
    executor: LiveExecutor,
    rect,
    towers,
    now_s: float,
    *,
    interval_s: float = 0.75,
    max_farms_per_tick: int = 2,
    urgent_defense: bool = False,
    farmers_xyr=None,
) -> bool:
    """Signature-safe wrapper passing `farmers_xyr` to `executor.maybe_sweep_bananas(...)` when supported."""
    fn = executor.maybe_sweep_bananas
    kwargs: dict = {
        "interval_s": interval_s,
        "max_farms_per_tick": max_farms_per_tick,
        "urgent_defense": urgent_defense,
    }
    try:
        params = inspect.signature(fn).parameters
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        if has_varkw or "farmers_xyr" in params:
            kwargs["farmers_xyr"] = farmers_xyr
    except (TypeError, ValueError):
        pass
    try:
        return bool(fn(rect, towers, now_s, **kwargs))
    except TypeError:
        kwargs.pop("farmers_xyr", None)
        return bool(fn(rect, towers, now_s, **kwargs))


MATCH_END_OUTCOMES = ("victory", "defeat", "match_ended")


def resolve_live_launch_config(
    args: argparse.Namespace,
    *,
    release_router: Path = DEFAULT_V5_RELEASE_ROUTER,
    release_ckpt: Path = DEFAULT_V5_RELEASE_CKPT,
) -> dict:
    """
    Resolve effective live architecture, checkpoint/router path, sampling mode
    (native `T=1.0` stochastic sampling by default for V5; argmax for legacy V2/V3 unless
    overridden via `--stochastic`/`--deterministic`), and decision cadence (`0.30s`
    for V5 matching `frame_skip=6` at 20 Hz, `0.25s` for legacy V2/V3) from CLI args.
    """
    v5_router_json = str(getattr(args, "v5_router_json", "") or "")
    v5_ensemble_json = str(getattr(args, "v5_ensemble_json", "") or "")
    v5_ckpt = str(getattr(args, "v5_ckpt", "") or "")
    ckpt = str(getattr(args, "ckpt", "") or "")
    arch = str(getattr(args, "arch", "auto") or "auto")
    old_school = bool(getattr(args, "old_school", False))
    override_dt = float(getattr(args, "decision_dt", 0.0) or 0.0)

    explicit_v5 = (arch == "v5") or bool(v5_ckpt) or bool(v5_router_json) or bool(v5_ensemble_json)
    explicit_legacy = (arch in ("v2", "v3")) or (arch == "auto" and bool(ckpt) and not explicit_v5)
    v5_rel = _default_v5_release(router_path=release_router, ckpt_path=release_ckpt)

    if explicit_v5:
        use_v5 = True
    elif explicit_legacy or old_school:
        use_v5 = False
    else:
        use_v5 = v5_rel is not None

    resolved_router = v5_router_json
    resolved_ensemble = v5_ensemble_json
    resolved_v5_ckpt = v5_ckpt
    resolved_legacy_ckpt: Optional[Path] = None

    if use_v5:
        if not resolved_router and not resolved_ensemble and not resolved_v5_ckpt:
            if ckpt:
                resolved_v5_ckpt = ckpt
            elif v5_rel is not None:
                kind, path = v5_rel
                if kind == "router":
                    resolved_router = str(path)
                else:
                    resolved_v5_ckpt = str(path)
    else:
        resolved_legacy_ckpt = Path(ckpt) if ckpt else _default_checkpoint(old_school=old_school, arch=arch)

    # Explicit --deterministic / --stochastic handling:
    # V5 defaults to native T=1.0 stochastic sampling (deterministic=False) matching training/eval
    # and preventing deterministic argmax loops; legacy V2/V3 keeps argmax default unless --stochastic.
    det_arg = getattr(args, "deterministic", None)
    stoch_arg = getattr(args, "stochastic", None)
    if det_arg is True:
        deterministic = True
    elif stoch_arg is True or det_arg is False:
        deterministic = False
    else:
        deterministic = not use_v5

    decision_dt = override_dt if override_dt > 0.0 else (V5_DECISION_DT if use_v5 else DECISION_DT)
    return {
        "use_v5": use_v5,
        "v5_router_json": resolved_router,
        "v5_ensemble_json": resolved_ensemble,
        "v5_ckpt": resolved_v5_ckpt,
        "legacy_ckpt": resolved_legacy_ckpt,
        "decision_dt": float(decision_dt),
        "deterministic": bool(deterministic),
    }


def configure_cpu_torch_threads(device: torch.device, torch_threads: int) -> Optional[int]:
    """Set PyTorch intra-op CPU threads when running on CPU (`torch_threads > 0`; `0` keeps default)."""
    n = int(torch_threads)
    if device.type == "cpu" and n > 0:
        torch.set_num_threads(n)
        return n
    return None


def evaluate_live_tick_gate(
    *,
    offline: bool,
    is_foreground: bool,
    map_confirmed: bool,
) -> Optional[str]:
    """
    Decide whether the live decision loop must pause/skip before running HUD/vision/policy/logging.

    Returns:
      - `None` when `--offline` is active (offline behavior stays 100% unchanged) or when live
        BTDB1 is both in the foreground AND `map_confirmed` is True.
      - `"background"` when live (`not offline`) and BTDB1 is not the foreground window.
      - `"unconfirmed_map"` when live (`not offline`) and map auto-detection is not yet confirmed.
    """
    if offline:
        return None
    if not is_foreground:
        return "background"
    if not map_confirmed:
        return "unconfirmed_map"
    return None


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Live BTDB1 Offside DFA AI Driver (Practice / Private Battle)")
    ap.add_argument("--arch", choices=["auto", "v2", "v3", "v5"], default="auto", help="Policy architecture (default: auto -> prefers V5 release router when present; use 'v2'/'v3' for legacy)")
    ap.add_argument("--ckpt", type=str, default="", help="Path to legacy v2/v3 GRU policy .pt checkpoint (or fallback for --arch v5)")
    ap.add_argument("--v5-ckpt", type=str, default="", help="Path to V5 1102/1103-dim oracle_ptr .pt checkpoint")
    ap.add_argument("--v5-ensemble-json", type=str, default="", help="Path to deploy_bundle.json, payoff_*_deploy_minimax.json, or v5_deploy_router_v1 JSON")
    ap.add_argument("--v5-router-json", type=str, default="", help="Alias for --v5-ensemble-json pointing to a v5_deploy_router_v1 map-aware router JSON")
    ap.add_argument("--map-slug", type=str, default="offside", help="Map slug for V5 oracle_ptr table (default: offside)")
    ap.add_argument("--disable-reserve", action="store_true", default=None, help="Force-mask V5 Reserve actions 18..23 (default: follow checkpoint metadata)")
    ap.add_argument("--decision-dt", type=float, default=0.0, help="Decision loop period in seconds (default: 0.30s for V5, 0.25s for legacy V2/V3)")
    ap.add_argument("--mode", choices=["auto", "practice", "private"], default="auto", help="Match mode")
    ap.add_argument("--map", type=str, default="auto", help="Map slug, .toml path, or 'auto' for pregame visual detection")
    ap.add_argument("--side", choices=["auto", "left", "right"], default="auto", help="Arena side (auto-mirrors right side!)")
    ap.add_argument("--hover-verify", action="store_true", default=True, help="Closed-loop Hover-Verify-Nudge for 1-2px live placements")
    ap.add_argument("--no-hover-verify", action="store_true", help="Disable closed-loop Hover-Verify-Nudge")
    ap.add_argument(
        "--use-farmer",
        action="store_true",
        default=False,
        help="Auto-place Monkey Farmer near first confirmed non-bank Banana Farm (default: off)",
    )
    ap.add_argument(
        "--max-farmers",
        type=int,
        default=2,
        help="Maximum Monkey Farmers to auto-place per match when --use-farmer is enabled (default: 2)",
    )
    ap.add_argument("--old-school", action="store_true", help="Old School ruleset (0 boosts, 0 spikes, 0 energy)")
    ap.add_argument("--live", action="store_true", help="Enable live mouse/hotkey control (omit for safe --dry-run)")
    ap.add_argument("--dry-run", action="store_true", help="Read-only advisor mode (prints AI actions, never clicks)")
    sampling_grp = ap.add_mutually_exclusive_group()
    sampling_grp.add_argument(
        "--stochastic",
        action="store_true",
        default=None,
        help="Sample from native T=1.0 policy distribution (default for V5 live play)",
    )
    sampling_grp.add_argument(
        "--deterministic",
        action="store_true",
        default=None,
        help="Greedy argmax action selection (useful for advisor/debugging; default for legacy V2/V3)",
    )
    ap.add_argument("--max-map-detect-attempts", type=int, default=20, help="Max auto-detect frames before aborting live control on unknown map (default: 20)")
    ap.add_argument("--offline", type=str, default="", help="Test offline on an image (.png) or video (.mp4)")
    ap.add_argument("--max-steps", type=int, default=0, help="Stop after N steps (0 = unlimited)")
    ap.add_argument("--ocr-every", type=int, default=1, help="Run HUD OCR every K steps (default 1 = 4Hz)")
    ap.add_argument("--track-hz", type=float, default=20.0, help="Sub-step visual bloon tracking rate between 4Hz decisions (default 20Hz; 0 = 4Hz only)")
    ap.add_argument("--no-temporal-tracker", action="store_true", help="Disable temporal 1D bloon tracker (fallback to raw single-frame vision)")
    ap.add_argument("--save-overlay", type=str, default="", help="Save annotated debug overlay PNG path")
    ap.add_argument("--log-file", type=str, default="", help="Tee stdout to a log file")
    ap.add_argument(
        "--log-match-dir",
        type=str,
        default=None,
        help="Directory for structured per-match JSONL telemetry (default: logs/live_matches in live/advisor mode; disabled during --offline unless explicitly set; pass 'none' to disable)",
    )
    ap.add_argument(
        "--snapshot-every-s",
        type=float,
        default=None,
        help="Periodic raw-frame JPEG snapshot interval in seconds (default: 5.0 in live/advisor mode; 0 to disable; auto-disabled during --offline unless explicitly set)",
    )
    ap.add_argument("--wait-for-match", action="store_true", help="Wait quietly until Pregame/Round HUD is visible before starting")
    ap.add_argument("--cpu", action="store_true", help="Force CPU inference")
    ap.add_argument(
        "--torch-threads",
        type=int,
        default=4,
        help="PyTorch CPU intra-op thread count when running on CPU (default: 4; 0 = leave default)",
    )
    args = ap.parse_args(argv)

    if args.log_file:
        lf_path = Path(args.log_file)
        lf_path.parent.mkdir(parents=True, exist_ok=True)
        _lf = open(lf_path, "w", encoding="utf-8", buffering=1)
        class _Tee:
            def __init__(self, a, b): self.a, self.b = a, b
            def write(self, s): self.a.write(s); self.b.write(s)
            def flush(self): self.a.flush(); self.b.flush()
        sys.stdout = _Tee(sys.stdout, _lf)
        sys.stderr = _Tee(sys.stderr, _lf)

    dry_run = (not args.live) or args.dry_run or bool(args.offline)
    device = torch.device("cpu" if (args.cpu or not torch.cuda.is_available()) else "cuda")
    applied_torch_threads = configure_cpu_torch_threads(device, args.torch_threads)
    if applied_torch_threads is not None:
        print(f"[btdb_live] CPU inference: torch.set_num_threads({applied_torch_threads})")

    specs = load_specs()
    if args.v5_ensemble_json and args.v5_router_json:
        ap.error("Provide at most one of --v5-ensemble-json or --v5-router-json")
    launch_cfg = resolve_live_launch_config(args)
    use_v5 = bool(launch_cfg["use_v5"])
    decision_dt = float(launch_cfg["decision_dt"])
    deterministic = bool(launch_cfg["deterministic"])
    v5_router_json = str(launch_cfg["v5_router_json"])
    v5_ensemble_json = str(launch_cfg["v5_ensemble_json"])
    v5_spec_json = v5_router_json or v5_ensemble_json
    v5_agent: Optional[V5LiveAgent] = None
    policy = None
    is_v3_policy = False
    hx = None

    initial_map_slug = args.map if args.map != "auto" else args.map_slug

    if use_v5:
        v5_ckpt = str(launch_cfg["v5_ckpt"])
        if not v5_ckpt and not v5_spec_json:
            ap.error("--arch v5 requires --v5-ckpt <path> (or --ckpt), --v5-ensemble-json <path>, or --v5-router-json <path>")
        src_desc = v5_spec_json if v5_spec_json else v5_ckpt
        print(f"[btdb_live] Loading V5 oracle_ptr agent: {src_desc} on {device} (map_slug={initial_map_slug})")
        v5_agent = V5LiveAgent(
            ckpt_path=(v5_ckpt if not v5_spec_json else None),
            ensemble_json=(v5_ensemble_json if v5_ensemble_json else None),
            router_json=(v5_router_json if v5_router_json else None),
            map_slug=initial_map_slug,
            device=device,
            deterministic=deterministic,
            disable_reserve=args.disable_reserve,
            specs=specs,
        )
    else:
        ckpt_path = launch_cfg["legacy_ckpt"]
        print(f"[btdb_live] Loading policy: {ckpt_path} on {device}")
        policy, is_v3_policy = load_policy(ckpt_path, device)
        hx = policy.init_hidden(1, device=device, dtype=torch.float32)

    player_side = "left" if args.side == "auto" else args.side
    hover_verify = bool(args.hover_verify and (not args.no_hover_verify) and (not dry_run))

    # Load initial map profile if explicitly specified (or Offside/map-slug placeholder until auto-detected).
    # Under `--map auto` in live control mode, MapDetectionGuard blocks ALL clicks until confident detection!
    map_profile = None
    explicit_map = (args.map != "auto") or (use_v5 and args.map_slug != "offside")
    map_guard = MapDetectionGuard(
        explicit_map=explicit_map,
        dry_run=dry_run,
        offline=bool(args.offline),
        max_attempts=int(args.max_map_detect_attempts),
    )
    if args.map != "auto":
        map_profile = load_map_profile(args.map, legacy_offside=(not use_v5 and not is_v3_policy and args.map.lower() == "offside"))
    else:
        map_profile = load_map_profile(initial_map_slug, legacy_offside=(not use_v5 and not is_v3_policy and initial_map_slug.lower() == "offside"))

    vision = OffsideVision(specs, enable_ocr=True)
    vision.set_map_profile(map_profile, player_side=player_side)
    use_temporal = not args.no_temporal_tracker
    bloon_physics = load_bloon_physics(map_path=map_profile.toml_path)
    bloon_tracker_p0 = TemporalBloonTracker(specs, physics=bloon_physics, is_opponent=False)
    bloon_tracker_p1 = TemporalBloonTracker(specs, physics=bloon_physics, is_opponent=True)
    bloon_tracker_p0.set_map_profile(map_profile)
    bloon_tracker_p1.set_map_profile(map_profile)
    initial_practice = (args.mode != "private")
    tracker = LiveStateTracker(
        specs,
        practice_mode=initial_practice,
        old_school=args.old_school,
        map_profile=map_profile,
        use_v3_obs=(is_v3_policy and not use_v5),
    )
    executor = LiveExecutor(
        dry_run=dry_run,
        old_school=args.old_school,
        player_side=player_side,
        hover_verify=hover_verify,
    )
    sync_executor_map_context(executor, map_profile, clean_bg_bgr=vision.ref_bgr, player_side=player_side)

    source = OfflineFrameSource(args.offline, step_s=decision_dt) if args.offline else WindowCapture()
    run_utc_start = datetime.now(timezone.utc)
    match_log_dir = resolve_match_log_dir(args.log_match_dir, offline=bool(args.offline))
    snapshot_every_s = resolve_snapshot_every_s(args.snapshot_every_s, offline=bool(args.offline))
    snapshotter = AsyncFrameSnapshotter(frames_dir=None, every_s=snapshot_every_s)
    match_logger = MatchTelemetryLogger(
        match_log_dir,
        utc_now=run_utc_start,
        snapshotter=(snapshotter if snapshotter.enabled else None),
    )
    router_or_ckpt_str = (
        (v5_spec_json if v5_spec_json else str(launch_cfg["v5_ckpt"]))
        if use_v5
        else str(launch_cfg["legacy_ckpt"] or "")
    )
    arch_short = "v5" if use_v5 else ("v3" if is_v3_policy else "v2")
    control_label = "offline" if args.offline else ("live" if not dry_run else "advisor")

    arch_label = (
        f"v5-OraclePtr({v5_agent.active_member.name})"
        if v5_agent is not None
        else ("v3-Universal" if is_v3_policy else "v2-Offside")
    )
    route_tag = (
        f" | Route={v5_agent.active_route_label} | Member={v5_agent.active_member.name}"
        if (v5_agent is not None and v5_agent.is_router)
        else ""
    )
    farmer_tag = f"Farmer=ON(max={max(0, int(args.max_farmers))})" if args.use_farmer else "Farmer=OFF"
    print(
        f"[btdb_live] Arch={arch_label}{route_tag} | Policy={'ARGMAX' if deterministic else 'STOCHASTIC(T=1.0)'} | Mode={args.mode}"
        f"{' (OLD SCHOOL)' if args.old_school else ''} | Map={map_profile.slug}{'' if map_guard.map_confirmed else ' (unconfirmed: waiting for auto-detect)'} | Side={args.side} | "
        f"HoverVerify={hover_verify} | {farmer_tag} | TemporalTrack={use_temporal}({args.track_hz:.0f}Hz) | "
        f"Control={'LIVE' if not dry_run else 'DRY-RUN (no clicks)'} | "
        f"Rate={1.0/decision_dt:.2f}Hz ({decision_dt*1000.0:.0f}ms) | Kill-switch: F9 or mouse top-left corner"
    )
    if not args.offline:
        print("[btdb_live] Make sure Dart=Slot 1, Farm=Slot 2, Ace=Slot 3!")

    if args.wait_for_match and not args.offline:
        print("[btdb_live] Waiting for BTDB1 match (Pregame / Round HUD in foreground) to appear...")
        while True:
            if executor.check_kill_switch():
                raise KillSwitchTriggered("Kill switch pressed while waiting for match")
            frame, rect = source.grab()
            if frame is not None and rect is not None and rect.is_foreground:
                hud_w = vision.read_hud(frame, check_practice=False)
                if hud_w.in_pregame or (hud_w.round_num is not None and hud_w.cash is not None and hud_w.eco is not None):
                    print(f"[btdb_live] Match detected! (pregame={hud_w.in_pregame}, R={hud_w.round_num}, cash={hud_w.cash})")
                    break
            time.sleep(0.25)

    step_idx = 0
    awake_tick_idx = 0
    exit_reason = "normal"
    side_resolved = (args.side != "auto")
    zero_lives_steps = 0
    modal_outcome_cand: Optional[str] = None
    modal_outcome_hits: int = 0
    last_farmer_attempt_s: float = -1e9
    last_hud = None
    last_wall = time.perf_counter()
    last_vis_wall = last_wall
    last_bg_log_wall = -1e9
    is_offline_image = bool(args.offline) and (Path(args.offline).suffix.lower() not in {".mp4", ".avi", ".mkv", ".mov"})

    try:
        while True:
            t_loop_start = time.perf_counter()
            if not args.offline and executor.check_kill_switch():
                raise KillSwitchTriggered("Kill switch pressed before step")

            frame, rect = source.grab()
            if frame is None or rect is None:
                if args.offline:
                    print("[btdb_live] Offline source finished.")
                    break
                print("[btdb_live] Waiting for 'Bloons TD Battles' window...", end="\r", flush=True)
                time.sleep(0.5)
                last_wall = time.perf_counter()
                last_vis_wall = last_wall
                continue

            # Pause cleanly while BTDB1 is not in the foreground (live/advisor mode only):
            # skip OCR, vision, tracker updates, policy, executor, JSONL logging, and snapshots.
            if (
                evaluate_live_tick_gate(
                    offline=bool(args.offline),
                    is_foreground=bool(rect.is_foreground),
                    map_confirmed=True,
                )
                == "background"
            ):
                now_bg = time.perf_counter()
                last_wall = now_bg
                last_vis_wall = now_bg
                if (now_bg - last_bg_log_wall) >= 2.0:
                    print("[btdb_live] PAUSED (BTDB1 not in foreground) — waiting for window focus...")
                    last_bg_log_wall = now_bg
                time.sleep(0.15)
                continue

            # 0. Foreground Side + Map Auto-Detection (strict no-click until confirmed; aborts live mode on unknown map!)
            if (args.offline or rect.is_foreground) and ((not side_resolved) or (not map_guard.map_confirmed)):
                if not side_resolved:
                    player_side = detect_player_side(frame, practice_mode=(True if args.mode == "practice" else None))
                    vision.player_side = player_side
                    executor.player_side = player_side
                    if map_guard.map_confirmed or args.offline:
                        side_resolved = True
                    if map_guard.map_confirmed:
                        sync_executor_map_context(
                            executor,
                            map_profile,
                            clean_bg_bgr=vision.ref_bgr,
                            player_side=player_side,
                        )
                if not map_guard.map_confirmed:
                    det = auto_detect_map(frame, side=player_side)
                    if det is not None:
                        det_slug, det_score = det
                        try:
                            map_profile = load_map_profile(
                                det_slug,
                                legacy_offside=(not use_v5 and not is_v3_policy and det_slug == "offside"),
                            )
                            vision.set_map_profile(map_profile, player_side=player_side)
                            tracker.set_map_profile(map_profile)
                            bloon_physics = load_bloon_physics(map_path=map_profile.toml_path)
                            bloon_tracker_p0.physics = bloon_physics
                            bloon_tracker_p1.physics = bloon_physics
                            bloon_tracker_p0.set_map_profile(map_profile)
                            bloon_tracker_p1.set_map_profile(map_profile)
                            if v5_agent is not None:
                                v5_agent.set_map(map_profile.slug)
                            sync_executor_map_context(
                                executor,
                                map_profile,
                                clean_bg_bgr=vision.ref_bgr,
                                player_side=player_side,
                            )
                            map_guard.record_success(map_profile.slug, det_score)
                            side_resolved = True
                            print(
                                f"[btdb_live] Auto-detected map='{map_profile.name}' (corr={det_score:.3f}, "
                                f"side={player_side}, empirical_lut={map_profile.has_empirical_terrain})"
                            )
                            if v5_agent is not None and v5_agent.is_router:
                                print(
                                    f"[btdb_live] Map-Router active: Map={map_profile.slug} | "
                                    f"Route={v5_agent.active_route_label} | Member={v5_agent.active_member.name}"
                                )
                        except Exception as e:
                            print(f"[btdb_live] WARNING: Auto-map load failed for {det_slug!r}: {e}")
                            if map_guard.record_failure():
                                exit_reason = "map_detect_abort"
                                print(
                                    f"[btdb_live] ABORT: Unknown/unloadable map after {map_guard.attempts} frames "
                                    f"(zero clicks emitted). Pass --map <slug> explicitly to override."
                                )
                                break
                    else:
                        should_abort = map_guard.record_failure()
                        if should_abort:
                            exit_reason = "map_detect_abort"
                            print(
                                f"[btdb_live] ABORT: Unknown map — auto-detection failed after {map_guard.attempts} frames "
                                f"(zero clicks emitted). Pass --map <slug> explicitly to override."
                            )
                            break
                        if args.offline:
                            print(
                                f"[btdb_live] WARNING: Offline frame map unrecognized — staying in dry-run advisor mode "
                                f"with placeholder '{map_profile.name}' (zero clicks emitted)."
                            )
                        elif map_guard.attempts == 1 or map_guard.attempts % 5 == 0:
                            print(
                                f"[btdb_live] WARNING: Map not yet identified (attempt {map_guard.attempts}/"
                                f"{map_guard.max_attempts}) — live clicks BLOCKED until map is confirmed."
                            )

            # Confirmed-map gate (live/advisor mode only): wait cleanly until map_guard.map_confirmed
            # before running HUD/vision/policy or writing the JSONL header & ticks.
            if (
                evaluate_live_tick_gate(
                    offline=bool(args.offline),
                    is_foreground=bool(rect.is_foreground),
                    map_confirmed=bool(map_guard.map_confirmed),
                )
                == "unconfirmed_map"
            ):
                now_mc = time.perf_counter()
                last_wall = now_mc
                last_vis_wall = now_mc
                time.sleep(0.15)
                continue

            now_wall = time.perf_counter()
            dt = decision_dt if args.offline else min(1.0, max(0.05, now_wall - last_wall))
            last_wall = now_wall
            tracker.advance_timers(dt)

            # 1. HUD OCR (sync cash, eco, lives, round, timer, mode)
            t_ocr0 = time.perf_counter()
            rollback_note = None
            if step_idx % max(1, args.ocr_every) == 0 or last_hud is None or modal_outcome_hits > 0:
                check_prac = (args.mode == "auto") or (step_idx == 0)
                hud = vision.read_hud(frame, check_practice=check_prac)
                if args.mode == "practice":
                    hud.is_practice_mode = True
                elif args.mode == "private":
                    hud.is_practice_mode = False
                rollback_note = tracker.update_from_hud(hud)
                if rollback_note:
                    print(f"  [reconcile] {rollback_note}")
                last_hud = hud
            else:
                hud = last_hud
            ocr_ms = (time.perf_counter() - t_ocr0) * 1000.0

            # 1b. Victory / Defeat / Match-Ended modal clean termination (Track B3)
            modal_block_clicks = False
            if not args.offline:
                raw_outcome = getattr(hud, "match_outcome", None)
                outcome = str(raw_outcome).strip().lower() if isinstance(raw_outcome, str) else None
                if outcome in MATCH_END_OUTCOMES:
                    modal_block_clicks = True
                    if modal_outcome_cand == outcome:
                        modal_outcome_hits += 1
                    elif modal_outcome_cand in ("victory", "defeat") and outcome == "match_ended":
                        # Brief Victory/Defeat banner transitioned into post-match Rematch screen:
                        # keep the more specific outcome label and confirm cleanly on frame 2.
                        modal_outcome_hits += 1
                    elif modal_outcome_cand == "match_ended" and outcome in ("victory", "defeat"):
                        modal_outcome_cand = outcome
                        modal_outcome_hits += 1
                    else:
                        modal_outcome_cand = outcome
                        modal_outcome_hits = 1

                    confirmed_outcome = str(modal_outcome_cand or outcome)
                    lives_zero = (tracker.lives_p0 <= 0) or (tracker.lives_p1 <= 0)
                    if modal_outcome_hits >= 2 or lives_zero:
                        if match_logger.enabled and not match_logger.header_written:
                            map_conf = 1.0 if explicit_map else float(map_guard.detected_score)
                            end_member = (
                                str(v5_agent.active_member.name)
                                if v5_agent is not None
                                else (str(Path(router_or_ckpt_str).stem) if router_or_ckpt_str else arch_short)
                            )
                            lp = match_logger.write_header(
                                router_path=router_or_ckpt_str,
                                map_slug=map_profile.slug,
                                map_confidence=map_conf,
                                player_side=player_side,
                                deterministic=deterministic,
                                active_member=end_member,
                                active_route=(
                                    v5_agent.active_route_label
                                    if (v5_agent is not None and v5_agent.is_router)
                                    else ""
                                ),
                                mode=("practice" if tracker.practice_mode else "private"),
                                control=control_label,
                                arch=arch_short,
                            )
                            if lp is not None:
                                print(f"[btdb_live] Match telemetry JSONL -> {lp}")
                        if snapshotter.enabled and rect.is_foreground:
                            if snapshotter.frames_dir is None:
                                if match_logger.file_path is not None:
                                    snapshotter.set_frames_dir(
                                        match_logger.file_path.parent / f"{match_logger.file_path.stem}_frames"
                                    )
                                elif not match_logger.enabled:
                                    ts_s = run_utc_start.strftime("%Y%m%dT%H%M%SZ")
                                    base_dir = match_log_dir if match_log_dir is not None else DEFAULT_MATCH_LOG_DIR
                                    mslug = _sanitize_slug(map_profile.slug, "unknown")
                                    pside = _sanitize_slug(player_side, "left")
                                    snapshotter.set_frames_dir(base_dir / f"match_{ts_s}_{mslug}_{pside}_frames")
                            capture_exit_fn = getattr(snapshotter, "capture_exit", None)
                            if callable(capture_exit_fn):
                                try:
                                    capture_exit_fn(
                                        frame,
                                        tick_idx=step_idx,
                                        elapsed_s=tracker.time_s,
                                        round_num=tracker.round_num,
                                        reason=confirmed_outcome,
                                    )
                                except TypeError:
                                    capture_exit_fn(frame)
                            else:
                                snapshotter.maybe_capture(
                                    frame,
                                    tick_idx=step_idx,
                                    elapsed_s=tracker.time_s,
                                    round_num=tracker.round_num,
                                    lives_p0=tracker.lives_p0,
                                    force_reason=confirmed_outcome,
                                )
                        exit_reason = confirmed_outcome
                        print(
                            f"[btdb_live] Match ended cleanly ({confirmed_outcome.upper()} modal detected at "
                            f"R{tracker.round_num} T={tracker.time_s:.1f}s, L={tracker.lives_p0}v{tracker.lives_p1})."
                        )
                        break
                else:
                    modal_outcome_cand = None
                    modal_outcome_hits = 0

            # 2. Own-pitch Bloon Track Histogram (auto-mirrors right side into canonical left-facing 480x640!)
            t_vis0 = time.perf_counter()
            own_is_right = (player_side == "right")
            left_pitch = vision.warp_pitch(frame, right_side=own_is_right)
            right_pitch = vision.warp_pitch(frame, right_side=(not own_is_right)) if not tracker.practice_mode else None
            maybe_calibrate_live_background(
                vision,
                executor,
                map_profile,
                left_pitch=left_pitch,
                right_pitch=right_pitch,
                in_pregame=bool(hud.in_pregame),
                n_own_towers=len(tracker.towers),
                is_foreground_or_offline=bool(args.offline or rect.is_foreground),
                player_side=player_side,
                map_confirmed=bool(map_guard.map_confirmed),
            )
            vis_note = call_confirm_pending_placement_visual(
                tracker,
                left_pitch,
                vision,
                current_cash=hud.cash,
            )
            if vis_note:
                print(f"  [reconcile] {vis_note}")
            excl = (
                [
                    (t.x, t.y, max(28.0, t.footprint_radius(specs) + 18.0))
                    for t in tracker.towers
                ]
                + [(sx, sy, 26.0) for (sx, sy, _r) in tracker.spike_piles_xyr]
                + [(fx, fy, 26.0) for (fx, fy, _fr) in tracker.farmers_xyr]
            )
            round_elapsed = max(0.0, tracker.time_s - tracker.round_start_time_s)
            now_vis = time.perf_counter()
            vis_dt = decision_dt if args.offline else min(1.0, max(0.01, now_vis - last_vis_wall))
            last_vis_wall = now_vis

            raw_hist_p0, raw_bloons_p0 = vision.extract_bloons(
                left_pitch,
                exclude_towers_xyr=excl,
                right_side=False,
                round_num=tracker.round_num,
                round_elapsed_s=round_elapsed,
            )
            if use_temporal:
                hist_p0, bloons_p0 = bloon_tracker_p0.update(
                    raw_bloons_p0,
                    dt=vis_dt,
                    round_num=tracker.round_num,
                    bloon_boost_active=False,
                    exclude_towers_xyr=excl,
                    single_frame_init=is_offline_image,
                )
            else:
                hist_p0, bloons_p0 = raw_hist_p0, raw_bloons_p0

            # 3. Right-pitch Opponent Vision (Private Battle only)
            hist_p1 = None
            bloons_p1 = []
            opp_towers = []
            if right_pitch is not None:
                raw_hist_p1, raw_bloons_p1 = vision.extract_bloons(
                    right_pitch,
                    right_side=True,
                    round_num=tracker.round_num,
                    round_elapsed_s=round_elapsed,
                )
                if use_temporal:
                    hist_p1, bloons_p1 = bloon_tracker_p1.update(
                        raw_bloons_p1,
                        dt=vis_dt,
                        round_num=tracker.round_num,
                        bloon_boost_active=(tracker.bloon_boost_active_s > 0.0),
                        single_frame_init=is_offline_image,
                    )
                else:
                    hist_p1, bloons_p1 = raw_hist_p1, raw_bloons_p1
                opp_towers = vision.extract_opp_towers(right_pitch)
                tracker.update_opp_towers(opp_towers)
            vis_ms = (time.perf_counter() - t_vis0) * 1000.0

            # Separate AI vs Sent bloons on each side (zero double-counting) and update visible enemy send spend
            if tracker.practice_mode:
                self_ai_bloons, self_sent_bloons = list(bloons_p0), []
                self_ai_hist = hist_p0
                self_sent_hist = np.zeros_like(hist_p0)
                opp_ai_bloons, opp_sent_bloons = [], []
                opp_ai_hist = None
                opp_sent_hist = None
            else:
                self_ai_bloons, self_sent_bloons = split_ai_vs_sent_bloons(bloons_p0, map_profile, tracker.round_num)
                self_ai_hist = build_bloon_hist(self_ai_bloons)
                self_sent_hist = build_bloon_hist(self_sent_bloons)
                if self_sent_bloons:
                    tracker.observe_self_sent_bloons(self_sent_bloons)
                if right_pitch is not None:
                    opp_ai_bloons, opp_sent_bloons = split_ai_vs_sent_bloons(bloons_p1, map_profile, tracker.round_num)
                    opp_ai_hist = build_bloon_hist(opp_ai_bloons)
                    opp_sent_hist = build_bloon_hist(opp_sent_bloons)
                else:
                    opp_ai_bloons, opp_sent_bloons = [], []
                    opp_ai_hist = None
                    opp_sent_hist = None

            # 4 & 5. Build observation + mask and run policy forward pass (V5 oracle_ptr OR legacy V2/V3)
            t_nn0 = time.perf_counter()
            did_exec = False
            exec_ms = 0.0
            hover_nudged = False
            reconcile_rolled_back = bool(
                (rollback_note and "rollback" in rollback_note.lower())
                or (vis_note and "rollback" in vis_note.lower())
            )
            exec_rolled_back = False
            is_awake_tick = True
            active_exec_attempted = False
            active_member_name = ""
            if v5_agent is not None:
                decoded, _obs_v5, _tmask_v5 = v5_agent.step_live(
                    tracker,
                    self_ai_hist=self_ai_hist,
                    self_sent_hist=self_sent_hist,
                    opp_ai_hist=opp_ai_hist,
                    opp_sent_hist=opp_sent_hist,
                    self_ai_bloons=self_ai_bloons,
                    self_sent_bloons=self_sent_bloons,
                    opp_ai_bloons=opp_ai_bloons,
                    opp_sent_bloons=opp_sent_bloons,
                    opp_towers=opp_towers,
                    map_profile=map_profile,
                    own_queued_sends=tracker.own_queued_sends,
                    respect_wait_cadence=(not is_offline_image),
                    deterministic=deterministic,
                )
                action_id = int(decoded.act_type)
                val_est = float(decoded.value_est)
                act_str = decoded.format_short()
                is_awake_tick = not bool(decoded.sleeping)
                active_member_name = str(decoded.active_member or v5_agent.active_member.name)
                nn_ms = (time.perf_counter() - t_nn0) * 1000.0

                is_active_action = is_awake_tick and (decoded.act_type not in (0, 1, 2))
                if is_active_action and map_guard.allow_live_clicks and rect.is_foreground and (not modal_block_clicks):
                    active_exec_attempted = True
                    t_ex0 = time.perf_counter()
                    plan = v5_agent.apply_decoded_action(decoded, tracker, map_profile=map_profile)
                    if plan.get("type") == "send":
                        plan.setdefault("round_num", int(tracker.round_num))
                    did_exec = executor.execute_plan(plan, rect, cap_sct=getattr(source, "_sct", None))
                    exec_ms = (time.perf_counter() - t_ex0) * 1000.0
                    hover_nudged = bool(plan.get("hover_nudged", False))
                    if not did_exec:
                        exec_rolled_back = bool(tracker.rollback_failed_plan(plan))
                    else:
                        if plan.get("type") == "place" and "tower_id" in plan:
                            tracker.update_tower_pos(int(plan["tower_id"]), float(plan["x"]), float(plan["y"]))
                        if use_temporal and (not tracker.practice_mode) and plan.get("type") == "send":
                            send_spec = plan.get("spec")
                            if send_spec is not None:
                                bloon_tracker_p1.enqueue_known_send(send_spec)
            else:
                obs_np = tracker.build_observation(hist_p0, bloon_hist_p1=hist_p1, opp_towers=opp_towers)
                mask_np = tracker.compute_action_mask()

                obs_t = torch.from_numpy(obs_np).unsqueeze(0).to(device)
                mask_t = torch.from_numpy(mask_np).unsqueeze(0).to(device)
                action_t, _lp, val_t, hx = policy.act(obs_t, mask_t, hx, deterministic=deterministic)
                action_id = int(action_t.item())
                val_est = float(val_t.item())
                nn_ms = (time.perf_counter() - t_nn0) * 1000.0

                act_str = action_name(action_id, specs)
                active_member_name = str(Path(router_or_ckpt_str).stem) if router_or_ckpt_str else arch_short

                # 6. Execute action (or log in dry-run)
                if action_id != 0 and map_guard.allow_live_clicks and rect.is_foreground and (not modal_block_clicks):
                    active_exec_attempted = True
                    t_ex0 = time.perf_counter()
                    plan = tracker.apply_action_optimistic(action_id)
                    if plan.get("type") == "send":
                        plan.setdefault("round_num", int(tracker.round_num))
                    did_exec = executor.execute_plan(plan, rect, cap_sct=getattr(source, "_sct", None))
                    exec_ms = (time.perf_counter() - t_ex0) * 1000.0
                    hover_nudged = bool(plan.get("hover_nudged", False))
                    if not did_exec:
                        exec_rolled_back = bool(tracker.rollback_failed_plan(plan))
                    else:
                        if plan.get("type") == "place" and "tower_id" in plan:
                            tracker.update_tower_pos(int(plan["tower_id"]), float(plan["x"]), float(plan["y"]))
                        if use_temporal and (not tracker.practice_mode) and 36 <= action_id <= 58:
                            send_idx = action_id - 36
                            if 0 <= send_idx < len(specs.sends):
                                bloon_tracker_p1.enqueue_known_send(specs.sends[send_idx])

            if match_logger.enabled and is_awake_tick:
                if not match_logger.header_written:
                    map_conf = 1.0 if explicit_map else float(map_guard.detected_score)
                    lp = match_logger.write_header(
                        router_path=router_or_ckpt_str,
                        map_slug=map_profile.slug,
                        map_confidence=map_conf,
                        player_side=player_side,
                        deterministic=deterministic,
                        active_member=active_member_name,
                        active_route=(v5_agent.active_route_label if (v5_agent is not None and v5_agent.is_router) else ""),
                        mode=("practice" if tracker.practice_mode else "private"),
                        control=control_label,
                        arch=arch_short,
                    )
                    if lp is not None:
                        print(f"[btdb_live] Match telemetry JSONL -> {lp}")
                match_logger.log_tick(
                    tick_idx=awake_tick_idx,
                    elapsed_s=tracker.time_s,
                    round_num=tracker.round_num,
                    cash=tracker.cash,
                    lives_p0=tracker.lives_p0,
                    lives_p1=tracker.lives_p1,
                    eco=tracker.eco,
                    n_own_towers=len(tracker.towers),
                    n_opp_towers=len(opp_towers),
                    n_self_ai_bloons=len(self_ai_bloons),
                    n_self_sent_bloons=len(self_sent_bloons),
                    action_str=act_str,
                    act_type=action_id,
                    value_est=val_est,
                    nn_ms=nn_ms,
                    exec_ms=exec_ms,
                    exec_ok=did_exec,
                    rolled_back=(exec_rolled_back or reconcile_rolled_back),
                    hover_nudged=hover_nudged,
                    active_member=active_member_name,
                )
                awake_tick_idx += 1

            # Capture raw clean full-client BGR frame (zero HUD overlay) via non-blocking async writer
            if snapshotter.enabled and (args.offline or rect.is_foreground):
                if snapshotter.frames_dir is None:
                    if match_logger.file_path is not None:
                        snapshotter.set_frames_dir(
                            match_logger.file_path.parent / f"{match_logger.file_path.stem}_frames"
                        )
                    elif not match_logger.enabled:
                        ts_s = run_utc_start.strftime("%Y%m%dT%H%M%SZ")
                        base_dir = match_log_dir if match_log_dir is not None else DEFAULT_MATCH_LOG_DIR
                        mslug = _sanitize_slug(map_profile.slug, "unknown")
                        pside = _sanitize_slug(player_side, "left")
                        snapshotter.set_frames_dir(base_dir / f"match_{ts_s}_{mslug}_{pside}_frames")
                snapshotter.maybe_capture(
                    frame,
                    tick_idx=step_idx,
                    elapsed_s=tracker.time_s,
                    round_num=tracker.round_num,
                    lives_p0=tracker.lives_p0,
                    rolled_back=bool(exec_rolled_back or reconcile_rolled_back),
                    exec_ok=(did_exec if active_exec_attempted else None),
                    is_active_action=bool(active_exec_attempted),
                )

            # 6b. Auto-place Monkey Farmer near confirmed/settled uncovered non-bank Banana Farm (Track B2)
            max_farmers = max(0, int(args.max_farmers))
            if (
                args.use_farmer
                and map_guard.allow_live_clicks
                and rect.is_foreground
                and (not modal_block_clicks)
                and len(tracker.farmers_xyr) < max_farmers
            ):
                if tracker.time_s < last_farmer_attempt_s:
                    last_farmer_attempt_s = -1e9
                if (tracker.time_s - last_farmer_attempt_s) >= 3.0:
                    hud_has_cash = (hud is not None) and (getattr(hud, "cash", None) is not None)
                    pending_empty = not bool(getattr(tracker, "_pending_queue", None) or (tracker._pending is not None))
                    target_farm = None
                    for t in tracker.towers:
                        if t.kind != KIND_FARM or t.is_bank():
                            continue
                        is_confirmed = bool(getattr(t, "cash_confirmed", False))
                        is_settled_no_ocr = (
                            (not hud_has_cash)
                            and pending_empty
                            and ((tracker.time_s - float(t.placed_time)) >= 1.5)
                        )
                        if (is_confirmed or is_settled_no_ocr) and (not tracker.has_farmer_covering(t.x, t.y)):
                            target_farm = t
                            break
                    if target_farm is not None:
                        xy = tracker.find_farmer_placement_xy(target_farm.x, target_farm.y, map_profile=map_profile)
                        if xy is not None:
                            last_farmer_attempt_s = tracker.time_s
                            fx, fy = xy
                            if call_place_farmer(executor, rect, fx, fy, cap_sct=getattr(source, "_sct", None)):
                                tracker.register_farmer(fx, fy)
                                excl.append((fx, fy, 26.0))
                                farm_slot_lbl = target_farm.obs_slot if target_farm.obs_slot >= 0 else target_farm.tower_id
                                print(
                                    f"[btdb_live] Placed Monkey Farmer #{len(tracker.farmers_xyr)} "
                                    f"at ({fx:.1f}, {fy:.1f}) covering Farm s{farm_slot_lbl}"
                                )

            if map_guard.allow_live_clicks and rect.is_foreground and (not modal_block_clicks):
                urgent_defense = bool(
                    did_exec
                    or len(self_sent_bloons) > 0
                    or any(b.track_frac >= 0.65 for b in bloons_p0)
                )
                call_maybe_sweep_bananas(
                    executor,
                    rect,
                    tracker.towers,
                    time.perf_counter(),
                    interval_s=0.75,
                    max_farms_per_tick=2,
                    urgent_defense=urgent_defense,
                    farmers_xyr=tracker.farmers_xyr,
                )

            # Save annotated debug overlay if requested
            if args.save_overlay and (step_idx == 0 or (args.max_steps > 0 and step_idx == args.max_steps - 1)):
                ov = vision.render_debug_overlay(frame, hud, bloons_p0, tracker.towers, act_str, val_est)
                out_p = Path(args.save_overlay)
                out_p.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(out_p), ov)
                print(f"[btdb_live] Saved debug overlay -> {out_p}")

            focus_tag = "FG" if rect.is_foreground else "PAUSED(bg)"
            if action_id != 0 or step_idx % 4 == 0 or args.offline:
                print(
                    f"[step {step_idx:04d} | {focus_tag}] R{tracker.round_num:02d} T={tracker.time_s:5.1f}s "
                    f"${tracker.cash:6.0f} E={tracker.eco:4.0f} L={tracker.lives_p0:3d}v{tracker.lives_p1:3d} "
                    f"Tow={len(tracker.towers):2d} OT={len(opp_towers):2d} Bln={len(bloons_p0):2d} | "
                    f"Act={act_str:22s} V={val_est:+.3f} "
                    f"({ocr_ms:.0f}+{vis_ms:.0f}+{nn_ms:.1f}ms)"
                    + (" [EXEC]" if did_exec else "")
                )

            step_idx += 1
            if not args.offline:
                if tracker.lives_p0 <= 0 or (not tracker.practice_mode and tracker.lives_p1 <= 0):
                    zero_lives_steps += 1
                    if zero_lives_steps >= 12:
                        exit_reason = "match_ended"
                        print(f"[btdb_live] Match ended cleanly (L={tracker.lives_p0}v{tracker.lives_p1} at R{tracker.round_num} T={tracker.time_s:.1f}s).")
                        break
                else:
                    zero_lives_steps = 0
            if args.max_steps > 0 and step_idx >= args.max_steps:
                break
            if args.offline and not Path(args.offline).suffix.lower() in {".mp4", ".avi", ".mkv", ".mov"}:
                break

            # Maintain exact policy cadence while sub-stepping temporal bloon tracking at --track-hz
            if not args.offline:
                sub_dt = (1.0 / args.track_hz) if (use_temporal and args.track_hz > (1.0 / decision_dt)) else 0.0
                target_next = t_loop_start + decision_dt
                if sub_dt > 0.0 and rect.is_foreground:
                    while True:
                        now_sub = time.perf_counter()
                        rem_total = target_next - now_sub
                        if rem_total <= 0.012:
                            break
                        sleep_s = min(sub_dt, rem_total - 0.004)
                        if sleep_s > 0.002:
                            time.sleep(sleep_s)
                        if executor.check_kill_switch():
                            raise KillSwitchTriggered("Kill switch pressed during sub-step tracking")
                        if (target_next - time.perf_counter()) <= 0.008:
                            break
                        sub_frame, sub_rect = source.grab()
                        if sub_frame is None or sub_rect is None or not sub_rect.is_foreground:
                            continue
                        t_sub = time.perf_counter()
                        dt_sub = min(0.5, max(0.005, t_sub - last_vis_wall))
                        last_vis_wall = t_sub
                        sub_elapsed = max(0.0, (tracker.time_s + (t_sub - last_wall)) - tracker.round_start_time_s)
                        sub_left = vision.warp_pitch(sub_frame, right_side=own_is_right)
                        _, sub_raw_p0 = vision.extract_bloons(
                            sub_left,
                            exclude_towers_xyr=excl,
                            right_side=False,
                            round_num=tracker.round_num,
                            round_elapsed_s=sub_elapsed,
                        )
                        bloon_tracker_p0.update(
                            sub_raw_p0,
                            dt=dt_sub,
                            round_num=tracker.round_num,
                            bloon_boost_active=False,
                            exclude_towers_xyr=excl,
                        )
                        if not tracker.practice_mode:
                            sub_right = vision.warp_pitch(sub_frame, right_side=(not own_is_right))
                            _, sub_raw_p1 = vision.extract_bloons(
                                sub_right,
                                right_side=True,
                                round_num=tracker.round_num,
                                round_elapsed_s=sub_elapsed,
                            )
                            bloon_tracker_p1.update(
                                sub_raw_p1,
                                dt=dt_sub,
                                round_num=tracker.round_num,
                                bloon_boost_active=(tracker.bloon_boost_active_s > 0.0),
                            )
                rem = target_next - time.perf_counter()
                if rem > 0.002:
                    time.sleep(rem)

    except KillSwitchTriggered as e:
        exit_reason = "kill_switch"
        print(f"\n[btdb_live] STOPPED SAFELY: {e}")
    except KeyboardInterrupt:
        exit_reason = "keyboard_interrupt"
        print("\n[btdb_live] Stopped via Ctrl+C.")
    finally:
        snap_stats = snapshotter.close(timeout=2.0)
        if snapshotter.enabled and snap_stats.get("saved_count", 0) > 0:
            print(
                f"[btdb_live] Raw-frame snapshots saved={snap_stats['saved_count']} "
                f"dropped={snap_stats['dropped_count']} -> {snap_stats['frames_dir']}"
            )
        match_logger.close(exit_reason=exit_reason)
        source.close()


if __name__ == "__main__":
    main()
