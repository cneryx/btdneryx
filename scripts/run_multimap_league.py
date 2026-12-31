"""
Continuous Multi-Map AlphaStar-Style Pure-RL League Orchestrator (`scripts/run_multimap_league.py`).

Trains a SINGLE unified multi-map policy (`main_c{c}.pt`, NO 5-bot mixture!) via a continuous
empirical-threat PFSP league across a strictly zero-leakage 32-slot (24 unique map) pool:
  - Step A (`main_unified`, 600u, mode=31, league_frac=0.80, pfsp=nash_adapt, k_sim=8, 256x512)
  - Step B (`exp_main`, 400u, mode=28, league_frac=1.0 vs main_c{c}, 240g multi-map gate >= 53%)
  - Step C (`exp_league`, 400u, mode=28, league_frac=1.0, pfsp=hard vs full pool + main_c{c}, 240g gate >= 53%)
  - Step D (Single-Model Unified Eval Gate: TRAIN_R14 + OOD25 + Offside suite + pool Offside/24-map H2H
            + every 3rd cycle 3-Seed Best-Iterate Exploitability with auto-promotion + cycle pruning)
"""

from __future__ import annotations

import argparse, datetime as _dt, json, os, shutil, subprocess, sys, time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl.map_partitions import POOL_RESERVE_SET, TRAIN_R14_SET, assert_zero_leakage, resolve_map_paths
from scripts.eval_verdict_utils import evaluate_single_policy_verdict

PY_EXE = sys.executable

# Immutable Cycle-0 Seed Pool (8 Verified Unmasked decoupled_v1 Checkpoints)
SEED_POOL_SPECS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("exp_farm18_self", ("checkpoints_offside_farm_s18/exp_farm18_self/latest.pt",)),
    ("exp_farm18_cross", ("checkpoints_offside_farm_s18/exp_farm18_cross/latest.pt",)),
    ("farm_s18_counter", ("checkpoints_offside_farm_s18/farm_s18_counter/ckpt_u750.pt", "checkpoints_offside_farm_s18/farm_s18_counter/latest.pt")),
    ("farm_s17_wB", ("checkpoints_offside_farm_s17/farm_s17_wB/ckpt_u650.pt", "checkpoints_offside_farm_s17/farm_s17_wB/latest.pt")),
    ("farm_s16_wB", ("checkpoints_offside_farm_s16/farm_s16_wB/ckpt_u700.pt", "checkpoints_offside_farm_s16/farm_s16_wB/latest.pt")),
    ("offside_s18_rush_defender", ("checkpoints_offside_farm_s18/offside_s18_rush_defender/ckpt_u500.pt", "checkpoints_offside_farm_s18/offside_s18_rush_defender/latest.pt")),
    ("offside_s14_jugg_defender", ("checkpoints_offside_farm_s14/offside_s14_jugg_defender/ckpt_u450.pt", "checkpoints_offside_farm_s14/offside_s14_jugg_defender/latest.pt", "checkpoints_offside_farm_s18/league_core_14/offside_s14_jugg_defender.pt")),
    ("farm_s13_flagship", ("checkpoints_offside_farm_s13/farm_s13_flagship/ckpt_u750.pt", "checkpoints_offside_farm_s13/farm_s13_flagship/latest.pt")),
)
SEED_ANCHOR_NAMES: Tuple[str, ...] = tuple(name for name, _ in SEED_POOL_SPECS)
DEFAULT_WARM_START = "checkpoints_offside_farm_s16/farm_s16_wB/ckpt_u700.pt"
LONG_ENDURANCE_MAPS: Tuple[str, ...] = ("vortex", "mondrian", "race_track", "marsh")
REMAINING_R14_PEERS: Tuple[str, ...] = ("battle_sands", "water_hazard", "roadblock", "concrete_alley", "lily_pads", "dreadbloon", "circuit_board", "inlets", "in_ruins", "area_52", "a_game")
STRATEGIC_RESERVE_MAPS: Tuple[str, ...] = ("glacier_melt", "industrial_zone", "bloonarius", "farmyard", "riverside", "shapes", "sprinkler", "ghostly_coast")
TRAIN_POOL_SLOTS: Tuple[str, ...] = ("offside",) * 5 + tuple(m for m in LONG_ENDURANCE_MAPS for _ in range(2)) + REMAINING_R14_PEERS + STRATEGIC_RESERVE_MAPS
UNIQUE_TRAIN_MAPS: Tuple[str, ...] = tuple(dict.fromkeys(TRAIN_POOL_SLOTS))
MAX_ACTIVE_POOL, MAX_MAIN_SNAPS, H2H_CHUNK_SIZE, RUSH_PROTECT_SLOTS, CROSS_PROTECT_SLOTS = 24, 2, 24, 3, 1
OFFSIDE_RUSH_ANCHORS: Tuple[str, ...] = ("offside_s18_rush_defender",)
OFFSIDE_TEMPO_ANCHORS: Tuple[str, ...] = ("offside_s14_jugg_defender",)
AUDIT_ITERATES: Tuple[int, ...] = (100, 200, 300, 400)
AUDIT_ROLE_MAP: Dict[str, str] = {"s1_main": "audit_main", "s2_cross": "audit_cross", "s3_rush": "audit_rush"}

BASE_PPO_FLAGS: Tuple[str, ...] = (
    "--actor-adam-eps", "1e-7", "--clip-coef", "0.15", "--target-kl", "0.02", "--gamma", "1.0", "--gae-lambda", "0.996",
    "--kl-anchor-coef", "0.0", "--shaping", "0.0", "--max-ticks", "28000", "--map-summary-dim", "48", "--tower-encoder-mode", "decoupled_v1",
    "--sim2real", "--wait1-only", "--disable-reserve", "--search-every", "0",
    "--no-dual-selfplay", "--v4-league-frac", "0", "--allow-hash-mismatch", "--ppo-epochs", "2", "--minibatches", "8",
)
EXPLOITER_PPO_FLAGS: Tuple[str, ...] = (
    "--lr", "2.0e-4", "--lr-end", "4.0e-5", "--critic-lr", "5.0e-4",
    "--ent-coef", "0.004", "--ent-coef-end", "0.0005", "--sub-ent-mult", "0.10",
    "--num-envs", "512", "--rollout-steps", "256", "--critic-warmup-updates", "0", "--no-zero-critic-farm-p2-init",
)


def _utc_now() -> str: return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _resolve_path(raw: str) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else ((REPO_ROOT / p) if (REPO_ROOT / p).exists() else (Path.cwd() / p if (Path.cwd() / p).exists() else REPO_ROOT / p))


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _log(msg: str, log_file: Optional[Path] = None) -> None:
    line = f"[{_utc_now()}][MultiMapLeague] {msg}"
    print(line, flush=True)
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with open(log_file, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.is_file():
        try:
            if os.path.samefile(src, dst): return
        except OSError: pass
        dst.unlink()
    try: os.link(src, dst)
    except OSError: shutil.copy2(src, dst)


def _is_r13_rusher(e: Mapping[str, Any]) -> bool:
    off_r, mm_r = float(e.get("offside_avg_round", 0.0) or 0.0), float(e.get("avg_round", 99.0) or 99.0)
    return (0.0 < (off_r if off_r > 0.0 else mm_r) <= 15.0) or str(e.get("role", "")) == "audit_rush" or "rush" in str(e.get("name", ""))


def _is_cross_exploiter(e: Mapping[str, Any]) -> bool: return str(e.get("role", "")) == "audit_cross" or "cross" in str(e.get("name", ""))


def _upsert_promoted(
    state: Dict[str, Any], *, name: str, src: Path, ckpt_root: Path, cycle: int, role: str,
    wr_pct: float, avg_round: float, offside_avg_round: float = 0.0, threat_wr: Optional[float] = None,
) -> Path:
    dst = ckpt_root / "promoted" / f"{name}.pt"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    tw = float(wr_pct) if threat_wr is None else float(threat_wr)
    state["promoted_exploiters"] = [e for e in state["promoted_exploiters"] if e["name"] != name] + [{
        "name": name, "path": str(dst), "cycle": cycle, "role": role, "threat_wr": round(tw, 2),
        "threat_multimap_wr": round(float(wr_pct), 2), "avg_round": round(float(avg_round), 2),
        "offside_avg_round": round(float(offside_avg_round), 2),
    }]
    return dst


def resolve_seed_pool() -> Dict[str, Path]:
    resolved, missing = {}, []
    for name, cands in SEED_POOL_SPECS:
        found = next((_resolve_path(r) for r in cands if _resolve_path(r).is_file()), None)
        (resolved.__setitem__(name, found) if found is not None else missing.append(f"{name} ({', '.join(cands)})"))
    if missing: raise FileNotFoundError(f"Missing Cycle-0 seed checkpoint(s): {'; '.join(missing)}")
    return resolved


def validate_training_pool(maps_dir: str = "data/maps") -> Tuple[List[str], List[str], Dict[str, Any]]:
    if len(TRAIN_POOL_SLOTS) != 32 or len(UNIQUE_TRAIN_MAPS) != 24:
        raise RuntimeError(f"Expected 32 slots / 24 unique maps, got {len(TRAIN_POOL_SLOTS)} / {len(UNIQUE_TRAIN_MAPS)}.")
    if any(m not in POOL_RESERVE_SET for m in STRATEGIC_RESERVE_MAPS): raise ValueError("Strategic reserve map outside POOL_RESERVE_SET.")
    if any(m not in TRAIN_R14_SET for m in ("offside",) + LONG_ENDURANCE_MAPS + REMAINING_R14_PEERS): raise ValueError("In-pool map outside TRAIN_R14_SET.")
    audit = assert_zero_leakage(TRAIN_POOL_SLOTS, allow_held_out=False)
    return resolve_map_paths(TRAIN_POOL_SLOTS, maps_dir=maps_dir), resolve_map_paths(UNIQUE_TRAIN_MAPS, maps_dir=maps_dir), audit


def run_subprocess(cmd: Sequence[str], *, log_path: Optional[Path] = None, label: str = "") -> float:
    t0 = time.perf_counter()
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(f"\n[{_utc_now()}] CMD ({label}): {' '.join(cmd)}\n"); fh.flush()
            proc = subprocess.run(list(cmd), cwd=str(REPO_ROOT), stdout=fh, stderr=subprocess.STDOUT)
    else:
        proc = subprocess.run(list(cmd), cwd=str(REPO_ROOT))
    if proc.returncode != 0:
        tail = "\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-25:]) if (log_path and log_path.is_file()) else ""
        raise RuntimeError(f"Subprocess failed ({label}, rc={proc.returncode}): {' '.join(cmd)}\n{tail}")
    return round(time.perf_counter() - t0, 2)


def build_train_v5_cmd(
    *, run_name: str, save_dir: Path, init_ckpt: Path, map_paths: Sequence[str], updates: int, mode: int,
    league_dir: Path, league_frac: float, pfsp_mode: str, pfsp_k_sim: int, seed: int, data_dir: str = "data",
    is_main: bool = False, cycle: int = 1, reset_critic_farm_residuals: bool = False,
    payoff_json: Optional[Path] = None, fork_stages_json: str = "", fork_burnin: int = 4, save_every: int = 100,
    early_stop_wr: float = 0.0, early_stop_min_upd: int = 250, early_stop_streak: int = 50, log_file: Optional[Path] = None,
) -> List[str]:
    if is_main:
        if int(cycle) >= 7:
            lr_s, lr_e, c_lr, ent_s, ent_e, sw_ev, nash_fl, nash_cap = (
                ("8.0e-5", "2.5e-5", "3.0e-4", "0.0014", "0.00035", "1", "0.02", "0.18") if int(cycle) >= 13 else
                ("9.0e-5", "3.0e-5", "3.5e-4", "0.0016", "0.0004", "1", "0.02", "0.18") if int(cycle) == 12 else
                ("1.2e-4", "4.0e-5", "3.5e-4", "0.0020", "0.0005", ("1" if int(cycle) >= 10 else "2"), ("0.02" if int(cycle) >= 10 else "0.01"), "0.22")
            )
            role_flags = [
                "--lr", lr_s, "--lr-end", lr_e, "--critic-lr", c_lr,
                "--ent-coef", ent_s, "--ent-coef-end", ent_e, "--sub-ent-mult", "0.05",
                "--num-envs", "256", "--rollout-steps", "512", "--critic-warmup-updates", "10",
                "--pfsp-switch-every", sw_ev, "--pfsp-offside-slots", "2", "--pfsp-continuous-severity",
                "--pfsp-nash-min-floor", nash_fl, "--pfsp-nash-single-cap", nash_cap,
                "--pfsp-nash-min-explore", "30", "--pfsp-offside-track",
                "--decoupled-ptr-query", "--legal-target-cond",
            ] + (["--reset-critic-farm-residuals-init"] if (int(cycle) >= 12 and reset_critic_farm_residuals) else [])
        else:
            c_off = max(0, int(cycle) - 4)
            lr_s = max(8e-5, 1.2e-4 * (0.85 ** c_off))
            critic_lr, ent_s = max(3.0e-4, 4.0e-4 - 5e-5 * c_off), max(0.0012, 0.0020 * (0.82 ** c_off))
            role_flags = [
                "--lr", f"{lr_s:.6g}", "--lr-end", f"{0.25 * lr_s:.6g}", "--critic-lr", f"{critic_lr:.6g}",
                "--ent-coef", f"{ent_s:.6g}", "--ent-coef-end", "0.00035", "--sub-ent-mult", "0.05",
                "--num-envs", "256", "--rollout-steps", "512", "--critic-warmup-updates", "15",
                "--pfsp-switch-every", "1", "--pfsp-nash-min-floor", "0.03",
                "--pfsp-nash-single-cap", "0.16", "--pfsp-nash-min-explore", "30", "--pfsp-offside-track",
            ] + (["--reset-critic-farm-residuals-init"] if (int(cycle) == 4 or reset_critic_farm_residuals) else [])
    else:
        role_flags = list(EXPLOITER_PPO_FLAGS)
    cmd = [
        PY_EXE, "-m", "rl.train_v5", "--data-dir", data_dir, "--map-paths", *list(map_paths),
        "--save-dir", str(save_dir), "--run-name", run_name, "--init-ckpt", str(init_ckpt),
        "--league-dir", str(league_dir), "--league-frac", f"{float(league_frac):.4f}",
        "--pfsp-mode", pfsp_mode, "--pfsp-k-sim", str(int(pfsp_k_sim)), "--mode", str(int(mode)),
        "--updates", str(int(updates)), "--save-every", str(int(save_every)), "--seed", str(int(seed)),
        *BASE_PPO_FLAGS, *role_flags,
    ]
    if payoff_json is not None: cmd.extend(["--payoff-json", str(payoff_json)])
    if fork_stages_json: cmd.extend(["--fork-stages-json", fork_stages_json, "--fork-match-map", *([] if (is_main and int(cycle) >= 10) else ["--fork-include-bots"]), "--fork-burnin", str(int(fork_burnin))])
    if float(early_stop_wr) > 0.0: cmd.extend(["--exploiter-early-stop-wr", f"{float(early_stop_wr):.4f}", "--exploiter-early-stop-min-upd", str(int(early_stop_min_upd)), "--exploiter-early-stop-streak", str(int(early_stop_streak))])
    if log_file is not None: cmd.extend(["--log-file", str(log_file)])
    return cmd


def init_or_load_state(state_path: Path, seeds: Mapping[str, Path], warm_start: Path) -> Dict[str, Any]:
    if state_path.is_file():
        st = json.loads(state_path.read_text(encoding="utf-8"))
        st.setdefault("anchors", {}).update({nm: str(p) for nm, p in seeds.items()})
        st.setdefault("known_multimap_wrs", {})
        return st
    return {
        "schema": "v5_multimap_league_state_v1", "created_utc": _utc_now(), "completed_cycle": 0,
        "main_latest": str(warm_start), "anchors": {nm: str(p) for nm, p in seeds.items()},
        "main_snaps": [], "promoted_exploiters": [], "known_offside_wrs": {}, "known_multimap_wrs": {}, "cycles": {},
    }


def active_pool_entries(state: Mapping[str, Any]) -> Dict[str, str]:
    out = {nm: str(state["anchors"][nm]) for nm in SEED_ANCHOR_NAMES if nm in state["anchors"]}
    out.update({str(sn["name"]): str(sn["path"]) for sn in state.get("main_snaps", [])[-MAX_MAIN_SNAPS:]})
    out.update({str(ex["name"]): str(ex["path"]) for ex in state.get("promoted_exploiters", [])})
    return out


def enforce_pool_cap(state: Dict[str, Any]) -> List[str]:
    snaps = sorted(state.get("main_snaps", []), key=lambda x: int(x["cycle"]))[-MAX_MAIN_SNAPS:]
    state["main_snaps"] = snaps
    exp_cap = max(0, MAX_ACTIVE_POOL - len(SEED_ANCHOR_NAMES) - len(snaps))
    exps = list(state.get("promoted_exploiters", []))
    key_fn = lambda x: (float(x.get("threat_wr", 50.0)), int(x.get("cycle", 0)))
    prot = sorted([e for e in exps if _is_r13_rusher(e)], key=key_fn, reverse=True)[: min(RUSH_PROTECT_SLOTS, exp_cap)]
    prot_names = {str(e["name"]) for e in prot}
    prot += sorted([e for e in exps if str(e["name"]) not in prot_names and _is_cross_exploiter(e)], key=key_fn, reverse=True)[: min(CROSS_PROTECT_SLOTS, max(0, exp_cap - len(prot)))]
    prot_names = {str(e["name"]) for e in prot}
    live_others = sorted([e for e in exps if str(e["name"]) not in prot_names and float(e.get("threat_wr", 50.0)) >= 50.0], key=key_fn, reverse=True)
    keep = prot + live_others[: max(0, exp_cap - len(prot))]
    keep_names = {str(e["name"]) for e in keep}
    state["promoted_exploiters"] = keep
    return [str(e["name"]) for e in exps if str(e["name"]) not in keep_names]


def sync_league_dir(entries: Mapping[str, str], target_dir: Path) -> List[str]:
    target_dir.mkdir(parents=True, exist_ok=True)
    wanted = {f"{nm}.pt" for nm in entries}
    for old in target_dir.glob("*.pt"):
        if old.name not in wanted: old.unlink()
    for nm, src_str in sorted(entries.items()):
        src = Path(src_str)
        if not src.is_file(): raise FileNotFoundError(f"Pool checkpoint missing for '{nm}': {src}")
        _link_or_copy(src, target_dir / f"{nm}.pt")
    return sorted(entries.keys())


def prune_completed_cycle_artifacts(c_ckpt_dir: Path) -> Tuple[int, int]:
    """Prunes redundant target mirrors & intermediate ckpt_u*.pt/latest.pt; preserves train_metrics.jsonl."""
    files = [f for d in ("exp_league_targets", "exp_main_target") if (c_ckpt_dir / d).is_dir() for f in (c_ckpt_dir / d).rglob("*") if f.is_file()]
    n_files, n_bytes = len(files), sum(f.stat().st_size for f in files)
    for d in ("exp_league_targets", "exp_main_target"):
        if (c_ckpt_dir / d).is_dir(): shutil.rmtree(c_ckpt_dir / d, ignore_errors=True)
    for sd in [c_ckpt_dir / d for d in ("main_unified", "exp_main", "exp_league")] + sorted(c_ckpt_dir.glob("audit_*")):
        if sd.is_dir():
            for pat in ("ckpt_u*.pt", "latest.pt"):
                for f in sd.glob(pat): n_files, n_bytes = n_files + 1, n_bytes + f.stat().st_size; f.unlink()
    return n_files, n_bytes


def _pool_threat_wrs(state: Mapping[str, Any], regime: str = "pooled") -> Dict[str, float]:
    known_off, known_mm = state.get("known_offside_wrs") or {}, state.get("known_multimap_wrs") or {}
    exp_by = {str(e["name"]): e for e in state.get("promoted_exploiters", [])}
    out: Dict[str, float] = {}
    for nm in active_pool_entries(state):
        w_off = float(known_off[nm]) if nm in known_off else None
        w_mm = float(known_mm[nm]) if nm in known_mm else (float(exp_by[nm].get("threat_multimap_wr", exp_by[nm].get("threat_wr", 50.0))) if nm in exp_by else None)
        if regime == "offside": out[nm] = w_off if w_off is not None else (w_mm if w_mm is not None else 50.0)
        elif regime == "multimap": out[nm] = w_mm if w_mm is not None else (w_off if w_off is not None else 50.0)
        else: vals = [v for v in (w_off, w_mm) if v is not None]; out[nm] = max(vals) if vals else 50.0
    return out


def compute_main_prior_weights(state: Mapping[str, Any], cycle: int, regime: str = "pooled") -> Dict[str, float]:
    """Empirical threat prior for pooled/offside/multimap with C10+ permanent Offside rush maintenance floor."""
    pool = sorted(active_pool_entries(state).keys())
    k = len(pool)
    if k == 0: return {}
    threats = _pool_threat_wrs(state, regime=regime)
    exp_by = {str(e["name"]): e for e in state.get("promoted_exploiters", [])}
    snaps = {str(s["name"]) for s in state.get("main_snaps", [])}
    raw = {nm: (max(0.0, (threats[nm] - 35.0) / 65.0) ** 2) * (1.25 if (nm in exp_by and int(exp_by[nm].get("cycle", 0)) >= max(1, int(cycle) - 1)) else (1.15 if nm in snaps else 1.0)) for nm in pool}
    s_raw = sum(raw.values())
    q = {nm: 0.85 * ((raw[nm] / s_raw) if s_raw > 0.0 else (1.0 / k)) + 0.15 / k for nm in pool}
    min_fl, max_cap = (0.02, 0.18) if int(cycle) >= 12 else ((0.02, 0.22) if int(cycle) >= 10 else ((0.01, 0.22) if int(cycle) >= 7 else (0.03, 0.14)))
    base_lo, hi = min(min_fl, 0.5 / k), max(max_cap, 1.0 / k + 1e-6)
    if int(cycle) >= 10 and regime == "offside":
        lo_map = {nm: (0.08 if (nm in OFFSIDE_RUSH_ANCHORS or (nm in exp_by and _is_r13_rusher(exp_by[nm]))) else (0.06 if nm in OFFSIDE_TEMPO_ANCHORS else base_lo)) for nm in pool}
        s_lm = sum(lo_map.values())
        if s_lm > 0.85: lo_map = {nm: v * (0.85 / s_lm) for nm, v in lo_map.items()}
    else:
        lo_map = {nm: base_lo for nm in pool}
    s_lo, s_hi = 0.0, hi / max(min(q.values()), 1e-12)
    for _ in range(64):
        mid = 0.5 * (s_lo + s_hi)
        s_lo, s_hi = (mid, s_hi) if sum(max(lo_map[nm], min(hi, mid * q[nm])) for nm in pool) < 1.0 else (s_lo, mid)
    w = {nm: max(lo_map[nm], min(hi, 0.5 * (s_lo + s_hi) * q[nm])) for nm in pool}
    tot = sum(w.values())
    return {nm: round(w[nm] / tot, 8) for nm in pool}


def write_prior_payoff_json(
    pool_dir: Path, weights: Mapping[str, float], out_path: Path,
    known_attacker_wrs: Optional[Mapping[str, float]] = None,
    weights_off: Optional[Mapping[str, float]] = None, weights_mm: Optional[Mapping[str, float]] = None,
) -> Path:
    names = sorted(weights.keys())
    matrix = {a: {b: {"wr_pct": round(max(1.0, min(99.0, 100.0 - float(known_attacker_wrs[b]))), 2) if (known_attacker_wrs and b in known_attacker_wrs) else 50.0} for b in names if b != a} for a in names}
    nash_d: Dict[str, Any] = {"solver": "league_prior", "weights": dict(weights)}
    if weights_off: nash_d["weights_off"] = dict(weights_off)
    if weights_mm: nash_d["weights_mm"] = dict(weights_mm)
    _write_json_atomic(out_path, {"schema": "v5_nash_payoff_v1", "generated_utc": _utc_now(), "checkpoints": [{"meta": {"label": nm, "path": str(pool_dir / f"{nm}.pt")}} for nm in names], "h2h": {"matrix": matrix, "nash": nash_d}})
    return out_path


def run_h2h_worker(job_json_path: Path) -> int:
    import btdb_env
    import torch
    from rl.train_v5 import V5_OBS_DIM, build_sim2real_obs_mask
    from scripts.eval_v5_scoreboard import _load_v5_for_eval, evaluate_v5_h2h_pair

    spec = json.loads(job_json_path.read_text(encoding="utf-8"))
    data_dir = str(spec.get("data_dir", "data"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    s2r_mask = build_sim2real_obs_mask(int(V5_OBS_DIM), device, amp_dtype)
    offside_hash = str(btdb_env.sim_hash(data_dir, ["data/maps/offside.toml"]))
    cache: Dict[str, Tuple[Any, Dict[str, Any]]] = {}

    def _get(p_str: str) -> Tuple[Any, Dict[str, Any]]:
        k = str(Path(p_str).resolve())
        if k not in cache: cache[k] = _load_v5_for_eval(Path(p_str), device, amp_dtype, expected_sim_hash=offside_hash, allow_hash_mismatch=True)
        return cache[k]

    results: Dict[str, Any] = {}
    for pair in spec["pairs"]:
        m_a, meta_a = _get(pair["ckpt_a"])
        m_b, meta_b = _get(pair["ckpt_b"])
        kw = dict(
            model_a=m_a, model_b=m_b, data_dir=data_dir, map_paths=list(pair["map_paths"]),
            n_games=int(pair["n_games"]), batch_size=int(pair.get("batch_size", 120)),
            frame_skip=6, max_ticks=28000, greedy=False, sim2real_mask=s2r_mask, device=device, amp_dtype=amp_dtype,
            forbid_farm_a=bool(meta_a.get("forbid_farm", False)), forbid_farm_b=bool(meta_b.get("forbid_farm", False)),
            forbid_subbrf_farm_p2_a=bool(meta_a.get("forbid_subbrf_farm_p2", False)), forbid_subbrf_farm_p2_b=bool(meta_b.get("forbid_subbrf_farm_p2", False)),
            disable_reserve_a=bool(meta_a.get("disable_reserve", True)), disable_reserve_b=bool(meta_b.get("disable_reserve", True)),
            wait1_only_a=bool(meta_a.get("wait1_only", True)), wait1_only_b=bool(meta_b.get("wait1_only", True)), seed=int(pair.get("seed", 202601)),
        )
        try: res = evaluate_v5_h2h_pair(**kw, use_cuda_graph=(device.type == "cuda"))
        except RuntimeError:
            if device.type == "cuda": torch.cuda.empty_cache()
            res = evaluate_v5_h2h_pair(**kw, use_cuda_graph=False)
        results[str(pair["label"])] = {
            "wr_pct": float(res["wr_pct"]), "wdl": f"{res['a_wins']}-{res['draws']}-{res['b_wins']}",
            "games": int(res["completed"]), "seat_skew_pp": float(res.get("seat_skew_pp", 0.0)),
            "paired_ci95_pct": ([float(res["paired_ci_lo_pct"]), float(res["paired_ci_hi_pct"])] if ("paired_ci_lo_pct" in res and "paired_ci_hi_pct" in res) else res.get("paired_ci95_pct")),
            "avg_round": float(res.get("avg_round", 0.0)),
        }
    _write_json_atomic(Path(spec["out_json"]), {"timestamp_utc": _utc_now(), "results": results})
    return 0


def run_h2h_pairs_chunked(
    pairs: Sequence[Dict[str, Any]], *, work_dir: Path, tag: str, data_dir: str = "data", log_file: Optional[Path] = None,
) -> Dict[str, Dict[str, Any]]:
    work_dir.mkdir(parents=True, exist_ok=True)
    merged: Dict[str, Dict[str, Any]] = {}
    for c_idx in range(0, len(pairs), H2H_CHUNK_SIZE):
        chunk = list(pairs[c_idx : c_idx + H2H_CHUNK_SIZE])
        job_p = work_dir / f"h2h_{tag}_chunk{c_idx // H2H_CHUNK_SIZE}.json"
        out_p = work_dir / f"h2h_{tag}_chunk{c_idx // H2H_CHUNK_SIZE}_out.json"
        _write_json_atomic(job_p, {"data_dir": data_dir, "out_json": str(out_p), "pairs": chunk})
        run_subprocess([PY_EXE, str(Path(__file__).resolve()), "--h2h-worker-json", str(job_p)], log_path=log_file, label=f"h2h:{tag}:{c_idx // H2H_CHUNK_SIZE}")
        merged.update(json.loads(out_p.read_text(encoding="utf-8"))["results"])
    return merged


def _group_telem(per_map: Mapping[str, Any], slugs: Sequence[str]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k in ("peak_42_brf", "peak_30_plus", "brf_40_plus", "gz_per_game", "ace_pct", "smfc_per_game", "wr_pct"):
        vals = [float(per_map[s]["combined"][k]) for s in slugs if s in per_map and k in per_map[s].get("combined", {})]
        out[k] = round(sum(vals) / len(vals), 2 if k in ("ace_pct", "wr_pct") else 3) if vals else 0.0
    return out


def summarize_multimap_eval(mm_json: Mapping[str, Any]) -> Dict[str, Any]:
    suites = ((mm_json.get("subjects") or [{}])[0]).get("suites") or {}
    tr, o25 = suites.get("train_r14") or {}, suites.get("ood25") or {}
    return {
        "train_r14_mean_wr": float((tr.get("total") or {}).get("wr_pct", 0.0)), "train_r14_worst_map": str(tr.get("worst_map", "")),
        "train_r14_worst_wr": float(tr.get("worst_map_wr_pct", 0.0)), "long_maps": _group_telem(tr.get("per_map") or {}, LONG_ENDURANCE_MAPS),
        "ood9_mean_wr": float((o25.get("ood9") or {}).get("wr_pct", 0.0)), "ood25_mean_wr": float((o25.get("ood25") or o25.get("total") or {}).get("wr_pct", 0.0)),
        "ood25_worst_map": str(o25.get("worst_map", "")), "ood25_worst_wr": float(o25.get("worst_map_wr_pct", 0.0)),
        "ood_bc_bp": _group_telem(o25.get("per_map") or {}, ("bloon_circles", "battle_park")),
    }


def summarize_offside_eval(off_json: Mapping[str, Any]) -> Dict[str, Any]:
    mods = off_json.get("modules") or {}
    m1, m2, m4 = (mods.get("m1_farming_telemetry") or {}).get("pooled_full_games") or {}, mods.get("m2_bot_combat") or {}, mods.get("m4_v5_gauntlet") or {}
    return {
        "tier": str((off_json.get("config") or {}).get("tier", "fast")), "dfa_ref_wr": float((m2.get("dfa_ref") or {}).get("wr_pct", 0.0)),
        "r13_punisher_wr": float((m2.get("r13_punisher") or {}).get("wr_pct", 0.0)), "m4_mean_wr": float(m4.get("mean_score_pct", 0.0)),
        "max_20_plus": float(m1.get("max_20_plus", 0.0)), "peak_30_plus_r18": float(m1.get("peak_30_plus_r18", 0.0) or 0.0),
        "gates_passed": bool((off_json.get("gates") or {}).get("passed", False)),
    }


def render_progress_md(history: Sequence[Mapping[str, Any]], state: Mapping[str, Any]) -> str:
    lines = [
        "# Continuous Multi-Map Pure-RL League Progress", "",
        f"- **Updated (UTC):** `{_utc_now()}` | **Completed Cycles:** `{state.get('completed_cycle', 0)}`",
        f"- **Active Pool:** `{len(active_pool_entries(state))}/{MAX_ACTIVE_POOL}` (`8` anchors + `{len(state.get('main_snaps', []))}` snaps + `{len(state.get('promoted_exploiters', []))}` exploiters)",
        f"- **Single Main Policy:** `{state.get('main_latest', '')}`", "",
        "| Cycle | TRAIN_R14 (Worst) | OOD9 / OOD25 (Worst) | Long 4-2 BRF / 3-0+ / GZ / Ace% / SMFC | Offside DfaRef / M4 | Pool Max Atk | 3-Seed Best-Iter (Eff Worst / Verdict) | Promoted |",
        "| :---: | :---: | :---: | :---: | :---: | ---: | :---: | :--- |",
    ]
    for rec in history:
        mm, off, verd = rec.get("multimap_eval") or {}, rec.get("offside_eval") or {}, rec.get("audit_verdict")
        lm = mm.get("long_maps") or {}
        v_s = f"{verd['fresh_exploit_max_wr']:.1f}% (`eff={verd['effective_worst_attacker_wr']:.1f}%` **{verd['status']}**)" if verd else "—"
        lines.append(
            f"| C{rec['cycle']} | **{mm.get('train_r14_mean_wr', 0.0):.1f}%** (`{mm.get('train_r14_worst_map', '')}` {mm.get('train_r14_worst_wr', 0.0):.1f}%) "
            f"| {mm.get('ood9_mean_wr', 0.0):.1f}% / **{mm.get('ood25_mean_wr', 0.0):.1f}%** (`{mm.get('ood25_worst_map', '')}` {mm.get('ood25_worst_wr', 0.0):.1f}%) "
            f"| {lm.get('peak_42_brf', 0.0):.2f} / {lm.get('peak_30_plus', 0.0):.2f} / {lm.get('gz_per_game', 0.0):.2f} / {lm.get('ace_pct', 0.0):.1f}% / {lm.get('smfc_per_game', 0.0):.2f} "
            f"| {off.get('dfa_ref_wr', 0.0):.1f}% / {off.get('m4_mean_wr', 0.0):.1f}% | {rec.get('known_pool_max_wr', 0.0):.1f}% | {v_s} | `{', '.join(rec.get('promoted') or []) or 'none'}` |"
        )
    return "\n".join(lines) + "\n"


def _train_and_gate_exploiter(
    *, role: str, cycle: int, init_ckpt: Path, target_dir: Path, pfsp_mode: str, pfsp_k_sim: int,
    main_ckpt: Path, slot_paths: Sequence[str], unique_paths: Sequence[str], offside_map: Sequence[str], args: argparse.Namespace,
    state: Dict[str, Any], ckpt_root: Path, c_ckpt_dir: Path, c_log_dir: Path, seed_off: int, campaign_log: Path,
    early_stop_wr: float = 0.94,
) -> Tuple[Dict[str, Any], Optional[str]]:
    exp_dir = c_ckpt_dir / role
    exp_ckpt = exp_dir / "latest.pt"
    if not exp_ckpt.is_file():
        cmd = build_train_v5_cmd(
            run_name=f"{role}_c{cycle}", save_dir=exp_dir, init_ckpt=init_ckpt, map_paths=slot_paths,
            updates=args.exp_updates, mode=28, league_dir=target_dir, league_frac=1.0,
            pfsp_mode=pfsp_mode, pfsp_k_sim=pfsp_k_sim, seed=args.seed + cycle * 1000 + seed_off,
            data_dir=args.data_dir, fork_stages_json=(args.fork_stages_json if args.fork_exploiters else ""), save_every=100,
            early_stop_wr=early_stop_wr, early_stop_min_upd=250, early_stop_streak=50,
            log_file=c_log_dir / f"{role}.log",
        )
        dt = run_subprocess(cmd, label=f"c{cycle}:{role}")
        _log(f"[C{cycle} {role}] trained ({dt:.1f}s, init={init_ckpt.name})", campaign_log)
    lbl = f"{role}_c{cycle}"
    h2h_all = run_h2h_pairs_chunked(
        [{"label": lbl, "ckpt_a": str(exp_ckpt), "ckpt_b": str(main_ckpt), "map_paths": list(unique_paths),
          "n_games": args.exp_eval_games, "batch_size": 120, "seed": args.seed + cycle * 1000 + seed_off * 10},
         {"label": f"{lbl}_off", "ckpt_a": str(exp_ckpt), "ckpt_b": str(main_ckpt), "map_paths": list(offside_map),
          "n_games": args.pool_h2h_games, "batch_size": 100, "seed": args.seed + cycle * 1000 + seed_off * 10 + 5}],
        work_dir=c_log_dir / "h2h", tag=role, data_dir=args.data_dir, log_file=campaign_log,
    )
    h2h, h2h_off = h2h_all[lbl], h2h_all[f"{lbl}_off"]
    h2h["offside_wr_pct"], h2h["offside_wdl"], h2h["offside_avg_round"] = float(h2h_off["wr_pct"]), str(h2h_off["wdl"]), float(h2h_off.get("avg_round", 0.0))
    eff_wr = max(float(h2h["wr_pct"]), float(h2h_off["wr_pct"]))
    promoted_name: Optional[str] = None
    if eff_wr >= float(args.promote_wr_pct):
        _upsert_promoted(state, name=lbl, src=exp_ckpt, ckpt_root=ckpt_root, cycle=cycle, role=role, wr_pct=float(h2h["wr_pct"]),
                         avg_round=float(h2h.get("avg_round", 0.0)), offside_avg_round=float(h2h_off.get("avg_round", 0.0)), threat_wr=eff_wr)
        promoted_name = lbl
    _log(f"[C{cycle} {role}] vs main_c{cycle}: 24m={h2h['wr_pct']:.2f}% ({h2h['wdl']}) off={h2h_off['wr_pct']:.2f}% ({h2h_off['wdl']}) -> {'PROMOTED' if promoted_name else 'skipped'}", campaign_log)
    return h2h, promoted_name


def run_cycle(
    cycle: int, *, args: argparse.Namespace, state: Dict[str, Any], seeds: Mapping[str, Path],
    slot_paths: Sequence[str], unique_paths: Sequence[str], ckpt_root: Path, log_root: Path,
    pool_dir: Path, campaign_log: Path, init_override: Optional[Path] = None,
) -> Dict[str, Any]:
    c_ckpt_dir, c_log_dir, state_path = ckpt_root / f"cycle_{cycle}", log_root / f"cycle_{cycle}", log_root / "state.json"
    c_ckpt_dir.mkdir(parents=True, exist_ok=True)
    c_log_dir.mkdir(parents=True, exist_ok=True)
    _log(f"================ CYCLE {cycle} START ================", campaign_log)
    enforce_pool_cap(state)
    sync_league_dir(active_pool_entries(state), pool_dir)

    # Step A: Main Unified (C12+: mode=35, lfrac=0.8462; C10-11: mode=31, lfrac=0.85; C7-9: mode=30, lfrac=0.85)
    is_full = (cycle % 3 == 0) or bool(args.force_full_audit)
    main_mode, main_lfrac = (35, 0.8462) if int(cycle) >= 12 else ((31, 0.85) if int(cycle) >= 10 else ((30, 0.85) if int(cycle) >= 7 else (31, 0.80)))
    offside_map = resolve_map_paths(["offside"], maps_dir=str(Path(args.data_dir) / "maps"))
    main_ckpt = ckpt_root / f"main_c{cycle}.pt"
    if not main_ckpt.is_file():
        main_init = init_override if init_override is not None else Path(state["main_latest"])
        prior_json = write_prior_payoff_json(
            pool_dir, compute_main_prior_weights(state, cycle, "pooled"), c_log_dir / "main_prior_payoff.json",
            _pool_threat_wrs(state), weights_off=compute_main_prior_weights(state, cycle, "offside"),
            weights_mm=compute_main_prior_weights(state, cycle, "multimap"),
        )
        main_save = c_ckpt_dir / "main_unified"
        cmd_a = build_train_v5_cmd(
            run_name=f"main_unified_c{cycle}", save_dir=main_save, init_ckpt=main_init,
            map_paths=slot_paths, updates=args.main_updates, mode=main_mode, league_dir=pool_dir, league_frac=main_lfrac,
            pfsp_mode="nash_adapt", pfsp_k_sim=8, seed=args.seed + cycle * 1000 + 1, data_dir=args.data_dir,
            is_main=True, cycle=cycle, reset_critic_farm_residuals=bool(args.reset_critic_farm_p2),
            payoff_json=prior_json, fork_stages_json=args.fork_stages_json, fork_burnin=4, save_every=100,
            log_file=c_log_dir / "step_a_main_unified.log",
        )
        dt_a = run_subprocess(cmd_a, label=f"c{cycle}:main_unified")
        shutil.copy2(main_save / "latest.pt", main_ckpt)
        shutil.copy2(main_ckpt, ckpt_root / "main_latest.pt")
        state["main_latest"] = str(main_ckpt)
        snap_p = ckpt_root / "main_snaps" / f"main_c{cycle}_snap.pt"
        snap_p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(main_ckpt, snap_p)
        state["main_snaps"] = [s for s in state["main_snaps"] if s["name"] != f"main_c{cycle}_snap"] + [{"name": f"main_c{cycle}_snap", "path": str(snap_p), "cycle": cycle}]
        enforce_pool_cap(state)
        _write_json_atomic(state_path, state)
        _log(f"[C{cycle} Step A] main_unified done ({dt_a:.1f}s, init={main_init.name}) -> {main_ckpt}", campaign_log)

    # Step B: exp_main (400u vs ONLY main_c{c}; full 400u on is_full for D3 s1_main reuse!) + Step C: exp_league
    exp_main_target = c_ckpt_dir / "exp_main_target"
    sync_league_dir({f"main_c{cycle}": str(main_ckpt)}, exp_main_target)
    h2h_b, prom_b = _train_and_gate_exploiter(
        role="exp_main", cycle=cycle, init_ckpt=main_ckpt, target_dir=exp_main_target, pfsp_mode="uniform", pfsp_k_sim=1,
        main_ckpt=main_ckpt, slot_paths=slot_paths, unique_paths=unique_paths, offside_map=offside_map, args=args, state=state,
        ckpt_root=ckpt_root, c_ckpt_dir=c_ckpt_dir, c_log_dir=c_log_dir, seed_off=2, campaign_log=campaign_log,
        early_stop_wr=(0.0 if is_full else 0.94),
    )
    el_entries = {**active_pool_entries(state), f"main_c{cycle}": str(main_ckpt)}
    exp_league_targets = c_ckpt_dir / "exp_league_targets"
    sync_league_dir(el_entries, exp_league_targets)
    el_init = seeds["exp_farm18_cross"] if cycle % 3 == 1 else (seeds["offside_s18_rush_defender"] if cycle % 3 == 2 else main_ckpt)
    h2h_c, prom_c = _train_and_gate_exploiter(
        role="exp_league", cycle=cycle, init_ckpt=el_init, target_dir=exp_league_targets, pfsp_mode="hard", pfsp_k_sim=6,
        main_ckpt=main_ckpt, slot_paths=slot_paths, unique_paths=unique_paths, offside_map=offside_map, args=args, state=state,
        ckpt_root=ckpt_root, c_ckpt_dir=c_ckpt_dir, c_log_dir=c_log_dir, seed_off=3, campaign_log=campaign_log,
    )
    promoted = [p for p in (prom_b, prom_c) if p]
    evicted = enforce_pool_cap(state)
    sync_league_dir(active_pool_entries(state), pool_dir)
    _write_json_atomic(state_path, state)

    # Step D: Single-Model Unified Eval Gate (NO 5-Bot Mixture!)
    ood_games, off_tier = (args.full_ood_games, "full") if is_full else (args.fast_ood_games, "fast")

    mm_json_p = c_log_dir / "eval_multimap.json"
    if not mm_json_p.is_file():
        run_subprocess(
            [PY_EXE, str(REPO_ROOT / "scripts" / "eval_r14_multimap_suite.py"), "--ckpts", f"main_c{cycle}={main_ckpt}",
             "--suites", "train_r14,ood25", "--ood-games", str(ood_games), "--batch-size", "128", "--max-ticks", "28000",
             "--data-dir", args.data_dir, "--seed", str(args.seed + cycle * 100),
             "--out-json", str(mm_json_p), "--out-md", str(c_log_dir / "eval_multimap.md")],
            log_path=c_log_dir / "step_d1_multimap.log", label=f"c{cycle}:eval_multimap",
        )
    mm_summary = summarize_multimap_eval(json.loads(mm_json_p.read_text(encoding="utf-8")))

    off_json_p = c_log_dir / f"eval_offside_{off_tier}.json"
    if not off_json_p.is_file():
        run_subprocess(
            [PY_EXE, str(REPO_ROOT / "scripts" / "eval_offside_farm_suite.py"), "--ckpt", str(main_ckpt),
             "--tier", off_tier, "--data-dir", args.data_dir, "--seed", str(args.seed + cycle * 100 + 7),
             "--out-json", str(off_json_p), "--out-md", str(c_log_dir / f"eval_offside_{off_tier}.md")],
            log_path=c_log_dir / "step_d2_offside.log", label=f"c{cycle}:eval_offside_{off_tier}",
        )
    off_summary = summarize_offside_eval(json.loads(off_json_p.read_text(encoding="utf-8")))

    pool_now = active_pool_entries(state)
    pool_pairs = [
        {"label": nm, "ckpt_a": str(p), "ckpt_b": str(main_ckpt), "map_paths": offside_map,
         "n_games": args.pool_h2h_games, "batch_size": 100, "seed": args.seed + cycle * 1000 + 100 + i}
        for i, (nm, p) in enumerate(sorted(pool_now.items()))
    ]
    pool_h2h = run_h2h_pairs_chunked(pool_pairs, work_dir=c_log_dir / "h2h", tag="step_d2_pool_offside", data_dir=args.data_dir, log_file=campaign_log)
    known_wrs = {nm: round(float(r["wr_pct"]), 2) for nm, r in pool_h2h.items()}
    state["known_offside_wrs"] = known_wrs

    # Fast 120g 24-map H2H for top-6 threats + promoted exploiters (refreshes known_multimap_wrs)
    known_mm = {l: round(float(r["wr_pct"]), 2) for l, r in ((f"exp_main_c{cycle}", h2h_b), (f"exp_league_c{cycle}", h2h_c)) if l in pool_now}
    mm_avg_rnd = {l: round(float(r.get("avg_round", 0.0)), 2) for l, r in ((f"exp_main_c{cycle}", h2h_b), (f"exp_league_c{cycle}", h2h_c)) if l in pool_now}
    top6 = [nm for nm, _ in sorted(known_wrs.items(), key=lambda kv: kv[1], reverse=True)[:6]]
    mm_targets = [nm for nm in dict.fromkeys(top6 + [str(e["name"]) for e in state["promoted_exploiters"]]) if nm in pool_now and nm not in known_mm]
    if mm_targets:
        mm_pairs = [{"label": nm, "ckpt_a": str(pool_now[nm]), "ckpt_b": str(main_ckpt), "map_paths": list(unique_paths),
                     "n_games": args.mm_threat_h2h_games, "batch_size": 120, "seed": args.seed + cycle * 1000 + 300 + i} for i, nm in enumerate(mm_targets)]
        for nm, r in run_h2h_pairs_chunked(mm_pairs, work_dir=c_log_dir / "h2h", tag="step_d2_pool_multimap", data_dir=args.data_dir, log_file=campaign_log).items():
            known_mm[nm], mm_avg_rnd[nm] = round(float(r["wr_pct"]), 2), round(float(r.get("avg_round", 0.0)), 2)
    state["known_multimap_wrs"] = known_mm
    for ex in state["promoted_exploiters"]:
        nm = str(ex["name"])
        m_vals = [v for v in (known_wrs.get(nm), known_mm.get(nm)) if v is not None]
        if m_vals: ex["threat_wr"] = round(max(m_vals), 2)
        if nm in known_mm: ex["threat_multimap_wr"], ex["avg_round"] = known_mm[nm], mm_avg_rnd[nm]
        if nm in pool_h2h: ex["offside_avg_round"] = round(float(pool_h2h[nm].get("avg_round", 0.0)), 2)
    known_worst = max(known_wrs, key=lambda k: known_wrs[k]) if known_wrs else ""
    known_max_wr = float(known_wrs.get(known_worst, 0.0))

    # D3: Every 3rd Cycle 3-Seed Best-Iterate Exploitability (reuses Step B exp_main as s1_main!) + Offside refresh
    audit_verdict: Optional[Dict[str, Any]] = None
    if is_full:
        eval_jobs: List[Dict[str, Any]] = []
        iter_paths: Dict[str, Path] = {}
        for s_i, (s_nm, s_init) in enumerate((("s1_main", main_ckpt), ("s2_cross", seeds["exp_farm18_cross"]), ("s3_rush", seeds["offside_s18_rush_defender"]))):
            s_dir = (c_ckpt_dir / "exp_main") if s_nm == "s1_main" else (c_ckpt_dir / f"audit_{s_nm}")
            if not (s_dir / "latest.pt").is_file():
                cmd_s = build_train_v5_cmd(
                    run_name=f"audit_c{cycle}_{s_nm}", save_dir=s_dir, init_ckpt=s_init, map_paths=slot_paths,
                    updates=args.exp_updates, mode=28, league_dir=exp_main_target, league_frac=1.0,
                    pfsp_mode="uniform", pfsp_k_sim=1, seed=args.seed + cycle * 1000 + 500 + s_i,
                    data_dir=args.data_dir, fork_stages_json="", save_every=100,
                    early_stop_wr=0.0, log_file=c_log_dir / f"step_d3_{s_nm}.log",
                )
                run_subprocess(cmd_s, label=f"c{cycle}:audit_{s_nm}")
            for u in AUDIT_ITERATES:
                it_p = s_dir / f"ckpt_u{u}.pt"
                if not it_p.is_file() and u == args.exp_updates:
                    it_p = s_dir / "latest.pt"
                if it_p.is_file():
                    lbl_it = f"{s_nm}:u{u}"
                    iter_paths[lbl_it] = it_p
                    eval_jobs.append({"label": lbl_it, "ckpt_a": str(it_p), "ckpt_b": str(main_ckpt),
                                      "map_paths": list(unique_paths), "n_games": args.audit_eval_games, "batch_size": 120,
                                      "seed": args.seed + cycle * 1000 + 700 + s_i * 10 + (u // 100)})
        audit_h2h = run_h2h_pairs_chunked(eval_jobs, work_dir=c_log_dir / "h2h", tag="step_d3_audit", data_dir=args.data_dir, log_file=campaign_log)
        fresh_wrs: Dict[str, Dict[str, float]] = {}
        for lbl, r in audit_h2h.items():
            sn, it = lbl.split(":", 1)
            fresh_wrs.setdefault(sn, {})[it] = round(float(r["wr_pct"]), 2)
        best_meta: Dict[str, Tuple[str, str, float, Path, float]] = {}
        audit_off_pairs: List[Dict[str, Any]] = []
        for s_nm, it_map in sorted(fresh_wrs.items()):
            best_it = max(it_map, key=lambda k: it_map[k])
            best_wr = float(it_map[best_it])
            a_lbl = f"exp_main_c{cycle}" if (s_nm == "s1_main" and prom_b) else f"audit_{s_nm}_c{cycle}"
            it_p = iter_paths[f"{s_nm}:{best_it}"]
            best_meta[a_lbl] = (s_nm, best_it, best_wr, it_p, float(audit_h2h[f"{s_nm}:{best_it}"].get("avg_round", 0.0)))
            audit_off_pairs.append({"label": a_lbl, "ckpt_a": str(it_p), "ckpt_b": str(main_ckpt), "map_paths": offside_map,
                                    "n_games": args.pool_h2h_games, "batch_size": 100, "seed": args.seed + cycle * 1000 + 850 + len(audit_off_pairs)})
        for a_lbl, r_a in run_h2h_pairs_chunked(audit_off_pairs, work_dir=c_log_dir / "h2h", tag="step_d3_audit_offside", data_dir=args.data_dir, log_file=campaign_log).items():
            s_nm, _, best_wr, it_p, mm_r = best_meta[a_lbl]
            off_w, off_r = round(float(r_a["wr_pct"]), 2), round(float(r_a.get("avg_round", 0.0)), 2)
            known_wrs[a_lbl] = max(float(known_wrs.get(a_lbl, 0.0)), off_w)
            state["known_offside_wrs"][a_lbl] = known_wrs[a_lbl]
            state["known_multimap_wrs"][a_lbl] = round(best_wr, 2)
            if max(best_wr, off_w) >= float(args.promote_wr_pct):
                _upsert_promoted(state, name=a_lbl, src=it_p, ckpt_root=ckpt_root, cycle=cycle,
                                 role=("exp_main" if a_lbl == f"exp_main_c{cycle}" else AUDIT_ROLE_MAP.get(s_nm, f"audit_{s_nm}")),
                                 wr_pct=best_wr, avg_round=mm_r, offside_avg_round=off_r, threat_wr=max(best_wr, known_wrs[a_lbl]))
                if a_lbl not in promoted: promoted.append(a_lbl)
        known_worst = max(known_wrs, key=lambda k: known_wrs[k]) if known_wrs else ""
        known_max_wr = float(known_wrs.get(known_worst, 0.0))
        evicted.extend(enforce_pool_cap(state))
        sync_league_dir(active_pool_entries(state), pool_dir)
        audit_verdict = evaluate_single_policy_verdict(
            known_pool_attacker_wrs=known_wrs, fresh_exploiter_wrs=fresh_wrs, threshold=float(args.verdict_threshold_pct),
            policy_name=f"main_c{cycle}", wr_unit="pct", require_known_pool=True, min_fresh_seeds=3,
        )
        _log(f"[C{cycle} D3 AUDIT] {audit_verdict['status']} | known_max={audit_verdict['known_pool_max_wr']:.2f}% | fresh_3seed={audit_verdict['fresh_exploit_max_wr']:.2f}% | eff_worst={audit_verdict['effective_worst_attacker_wr']:.2f}%", campaign_log)

    rec: Dict[str, Any] = {
        "cycle": cycle, "timestamp_utc": _utc_now(), "main_ckpt": str(main_ckpt), "promoted": promoted,
        "evicted": evicted, "active_pool_size": len(active_pool_entries(state)), "exp_main_h2h": h2h_b,
        "exp_league_h2h": h2h_c, "multimap_eval": mm_summary, "offside_eval": off_summary,
        "known_pool_max_wr": known_max_wr, "known_pool_worst_attacker": known_worst,
        "known_pool_attacker_wrs": known_wrs, "known_multimap_wrs": state["known_multimap_wrs"], "audit_verdict": audit_verdict,
    }
    state["completed_cycle"] = cycle
    state["cycles"][str(cycle)] = rec
    _write_json_atomic(state_path, state)
    p_files, p_bytes = prune_completed_cycle_artifacts(c_ckpt_dir)
    _log(f"[C{cycle} PRUNE] removed {p_files} redundant files ({p_bytes / (1024**3):.2f} GB)", campaign_log)
    hist_p = log_root / "cycle_history.jsonl"
    with open(hist_p, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")
    history = [json.loads(ln) for ln in hist_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    (log_root / "progress.md").write_text(render_progress_md(history, state), encoding="utf-8")
    _log(f"================ CYCLE {cycle} COMPLETE ================", campaign_log)
    return rec


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Continuous Multi-Map AlphaStar-Style Pure-RL League Orchestrator.")
    for flg, kw in (
        ("--warm-start", dict(type=str, default=DEFAULT_WARM_START)), ("--override-main-init", dict(type=str, default="")),
        ("--reset-critic-farm-p2", dict(action="store_true", default=False)), ("--cycles", dict(type=int, default=6)),
        ("--main-updates", dict(type=int, default=600)), ("--exp-updates", dict(type=int, default=400)),
        ("--promote-wr-pct", dict(type=float, default=53.0)), ("--exp-eval-games", dict(type=int, default=240)),
        ("--pool-h2h-games", dict(type=int, default=100)), ("--mm-threat-h2h-games", dict(type=int, default=120)),
        ("--audit-eval-games", dict(type=int, default=200)), ("--fast-ood-games", dict(type=int, default=20)),
        ("--full-ood-games", dict(type=int, default=50)), ("--verdict-threshold-pct", dict(type=float, default=68.0)),
        ("--fork-stages-json", dict(type=str, default="")), ("--fork-match-map", dict(action="store_true", default=True)),
        ("--fork-exploiters", dict(action="store_true", default=False)), ("--ckpt-root", dict(type=str, default="checkpoints_multimap_league")),
        ("--log-root", dict(type=str, default="logs/multimap_league")), ("--data-dir", dict(type=str, default="data")),
        ("--seed", dict(type=int, default=202600)), ("--force-full-audit", dict(action="store_true")),
        ("--dry-run", dict(action="store_true")), ("--h2h-worker-json", dict(type=str, default="")),
    ):
        p.add_argument(flg, **kw)
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.h2h_worker_json:
        return run_h2h_worker(Path(args.h2h_worker_json))

    seeds = resolve_seed_pool()
    warm_start = _resolve_path(args.warm_start)
    if not warm_start.is_file():
        raise FileNotFoundError(f"Warm-start checkpoint not found: {warm_start}")
    if args.fork_stages_json:
        fs_p = _resolve_path(args.fork_stages_json)
        if not fs_p.is_file():
            raise FileNotFoundError(f"--fork-stages-json not found: {fs_p}")
        args.fork_stages_json = str(fs_p)

    slot_paths, unique_paths, leak_audit = validate_training_pool(maps_dir=str(Path(args.data_dir) / "maps"))
    ckpt_root, log_root = _resolve_path(args.ckpt_root), _resolve_path(args.log_root)
    pool_dir = ckpt_root / "pool"

    override_init: Optional[Path] = None
    if args.override_main_init:
        override_init = _resolve_path(args.override_main_init)
        if not override_init.is_file():
            raise FileNotFoundError(f"--override-main-init checkpoint not found: {override_init}")

    if args.dry_run:
        st_sim = init_or_load_state(log_root / "state.json", seeds, warm_start)
        ev_sim = enforce_pool_cap(st_sim)
        next_c = int(st_sim.get("completed_cycle", 0)) + 1
        prior_w, prior_off, prior_mm = (compute_main_prior_weights(st_sim, cycle=next_c, regime=r) for r in ("pooled", "offside", "multimap"))
        for pw_chk in (prior_w, prior_off, prior_mm):
            assert abs(sum(pw_chk.values()) - 1.0) < 1e-6 and set(pw_chk.keys()) == set(active_pool_entries(st_sim).keys())
        m_mode, m_lfrac = (35, 0.8462) if next_c >= 12 else ((31, 0.85) if next_c >= 10 else ((30, 0.85) if next_c >= 7 else (31, 0.80)))
        cmd_a = build_train_v5_cmd(
            run_name=f"main_unified_c{next_c}", save_dir=ckpt_root / f"cycle_{next_c}" / "main_unified", init_ckpt=(override_init or Path(st_sim["main_latest"])),
            map_paths=slot_paths, updates=args.main_updates, mode=m_mode, league_dir=pool_dir, league_frac=m_lfrac, pfsp_mode="nash_adapt", pfsp_k_sim=8,
            seed=args.seed + next_c * 1000 + 1, data_dir=args.data_dir, is_main=True, cycle=next_c, reset_critic_farm_residuals=bool(args.reset_critic_farm_p2),
            payoff_json=log_root / f"cycle_{next_c}" / "main_prior_payoff.json", fork_stages_json=args.fork_stages_json, fork_burnin=4,
        )
        cmd_b = build_train_v5_cmd(
            run_name=f"exp_main_c{next_c}", save_dir=ckpt_root / f"cycle_{next_c}" / "exp_main", init_ckpt=ckpt_root / f"main_c{next_c}.pt",
            map_paths=slot_paths, updates=args.exp_updates, mode=28, league_dir=ckpt_root / f"cycle_{next_c}" / "exp_main_target", league_frac=1.0,
            pfsp_mode="uniform", pfsp_k_sim=1, seed=args.seed + next_c * 1000 + 2, data_dir=args.data_dir,
            fork_stages_json=(args.fork_stages_json if args.fork_exploiters else ""), early_stop_wr=0.94,
        )
        cmd_c = build_train_v5_cmd(
            run_name=f"exp_league_c{next_c}", save_dir=ckpt_root / f"cycle_{next_c}" / "exp_league", init_ckpt=seeds["exp_farm18_cross"],
            map_paths=slot_paths, updates=args.exp_updates, mode=28, league_dir=ckpt_root / f"cycle_{next_c}" / "exp_league_targets", league_frac=1.0,
            pfsp_mode="hard", pfsp_k_sim=6, seed=args.seed + next_c * 1000 + 3, data_dir=args.data_dir,
            fork_stages_json=(args.fork_stages_json if args.fork_exploiters else ""), early_stop_wr=0.94,
        )
        for nm_c, cl in (("main_unified", cmd_a), ("exp_main", cmd_b), ("exp_league", cmd_c)):
            assert "--forbid-subbrf-farm-p2" not in cl and cl[cl.index("--kl-anchor-coef") + 1] == "0.0" and cl[cl.index("--shaping") + 1] == "0.0", nm_c
            assert cl[cl.index("--max-ticks") + 1] == "28000", nm_c
        assert "--no-zero-critic-farm-p2-init" not in cmd_a and "--pfsp-offside-track" in cmd_a and "--no-zero-critic-farm-p2-init" in cmd_b
        assert cmd_a[cmd_a.index("--num-envs") + 1] == "256" and cmd_a[cmd_a.index("--rollout-steps") + 1] == "512" and cmd_b[cmd_b.index("--num-envs") + 1] == "512"
        if next_c >= 7:
            assert cmd_a[cmd_a.index("--mode") + 1] == ("35" if next_c >= 12 else ("31" if next_c >= 10 else "30")) and cmd_a[cmd_a.index("--pfsp-offside-slots") + 1] == "2"
            assert "--pfsp-continuous-severity" in cmd_a and "--decoupled-ptr-query" in cmd_a and "--legal-target-cond" in cmd_a
            assert ("--reset-critic-farm-residuals-init" in cmd_a) == (next_c >= 12 and bool(args.reset_critic_farm_p2))
        if next_c >= 10:
            assert cmd_a[cmd_a.index("--pfsp-switch-every") + 1] == "1" and cmd_a[cmd_a.index("--pfsp-nash-min-floor") + 1] == "0.02" and "--fork-include-bots" not in cmd_a
        if next_c >= 12:
            assert cmd_a[cmd_a.index("--league-frac") + 1] == "0.8462" and cmd_a[cmd_a.index("--pfsp-nash-single-cap") + 1] == "0.18"
        print(json.dumps({
            "dry_run": "PASS", "btdb_env_imported": "btdb_env" in sys.modules, "seed_count": len(seeds), "next_cycle": next_c,
            "active_pool_size": len(prior_w), "evicted_on_sync": ev_sim, "warm_start": str(warm_start),
            "mode": m_mode, "league_frac": m_lfrac, "single_cap": (0.18 if next_c >= 12 else (0.22 if next_c >= 7 else 0.16)),
            "max_ticks": 28000, "pfsp_offside_slots": (2 if next_c >= 7 else 0),
            "pfsp_switch_every": (1 if next_c >= 10 else (2 if next_c >= 7 else 1)),
            "pfsp_nash_min_floor": (0.02 if next_c >= 10 else (0.01 if next_c >= 7 else 0.03)),
            "fork_include_bots": ("--fork-include-bots" in cmd_a), "decoupled_ptr_query": (next_c >= 7), "legal_target_cond": (next_c >= 7),
            "train_pool_slots": leak_audit["total_slots"], "train_pool_unique_maps": leak_audit["unique_maps"],
            "ood25_leakage_count": len(leak_audit["offending_slugs"]), "offside_slots": leak_audit["offside_slots"],
            f"cycle{next_c}_weights_off": prior_off, f"cycle{next_c}_weights_mm": prior_mm,
            "prior_weights_sum": round(sum(prior_w.values()), 8),
            "cli_checks": {"main_args": len(cmd_a), "exp_main_args": len(cmd_b), "exp_league_args": len(cmd_c)},
        }, indent=2))
        return 0

    campaign_log = log_root / "campaign.log"
    state = init_or_load_state(log_root / "state.json", seeds, warm_start)
    start_cycle = int(state.get("completed_cycle", 0)) + 1
    _log(f"Starting Multi-Map League: cycles={start_cycle}..{args.cycles} | slots={len(slot_paths)} (unique={len(unique_paths)}, ood25_leak=0) | warm_start={override_init or state['main_latest']}", campaign_log)
    for c in range(start_cycle, int(args.cycles) + 1):
        run_cycle(c, args=args, state=state, seeds=seeds, slot_paths=slot_paths, unique_paths=unique_paths,
                  ckpt_root=ckpt_root, log_root=log_root, pool_dir=pool_dir, campaign_log=campaign_log,
                  init_override=(override_init if c == start_cycle else None))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
