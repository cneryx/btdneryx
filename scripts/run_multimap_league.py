"""
Continuous Multi-Map AlphaStar-Style Pure-RL League Orchestrator (`scripts/run_multimap_league.py`).

Trains a SINGLE unified multi-map policy (`main_c{c}.pt`, NO 5-bot mixture!) via an equal-budget
continuous PFSP league across a strictly zero-leakage 32-slot (24 unique map) pool:
  - Step A (`main_unified`, 500u, mode=31, league_frac=0.70, pfsp=nash_adapt, k_sim=6)
  - Step B (`exp_main`, 400u, mode=28, league_frac=1.0 vs main_c{c}, 240g multi-map gate >= 53%)
  - Step C (`exp_league`, 400u, mode=28, league_frac=1.0, pfsp=hard vs full pool + main_c{c}, 240g gate >= 53%)
  - Step D (Single-Model Unified Eval Gate: TRAIN_R14 + OOD25 + Offside suite + all-pool Offside H2H
            + every 3rd cycle 3-Seed Best-Iterate Exploitability via `eval_verdict_utils.py`)
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import shutil
import subprocess
import sys
import time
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
S18_NASH_EXPLOITERS: Tuple[str, ...] = ("exp_farm18_self", "exp_farm18_cross")
DEFAULT_WARM_START = "checkpoints_offside_farm_s16/farm_s16_wB/ckpt_u700.pt"

# Exact 32-Slot Zero-Leakage Multi-Map Training Pool (24 Unique Maps, 0% OOD25 overlap)
LONG_ENDURANCE_MAPS: Tuple[str, ...] = ("vortex", "mondrian", "race_track", "marsh")
REMAINING_R14_PEERS: Tuple[str, ...] = (
    "battle_sands", "water_hazard", "roadblock", "concrete_alley", "lily_pads",
    "dreadbloon", "circuit_board", "inlets", "in_ruins", "area_52", "a_game",
)
STRATEGIC_RESERVE_MAPS: Tuple[str, ...] = (
    "glacier_melt", "industrial_zone", "bloonarius", "farmyard",
    "riverside", "shapes", "sprinkler", "ghostly_coast",
)
TRAIN_POOL_SLOTS: Tuple[str, ...] = (
    ("offside",) * 5 + tuple(m for m in LONG_ENDURANCE_MAPS for _ in range(2)) + REMAINING_R14_PEERS + STRATEGIC_RESERVE_MAPS
)
UNIQUE_TRAIN_MAPS: Tuple[str, ...] = tuple(dict.fromkeys(TRAIN_POOL_SLOTS))

MAX_ACTIVE_POOL, MAX_MAIN_SNAPS, H2H_CHUNK_SIZE = 24, 4, 12
AUDIT_ITERATES: Tuple[int, ...] = (100, 200, 300, 400)

# Equal Main & Exploiter Optimization / Exploration Budget (ZERO main handicap, ZERO KL leash, ZERO sub-BRF mask)
UNIFIED_PPO_FLAGS: Tuple[str, ...] = (
    "--lr", "2.0e-4", "--lr-end", "4.0e-5", "--critic-lr", "5.0e-4", "--actor-adam-eps", "1e-7",
    "--ent-coef", "0.004", "--ent-coef-end", "0.0005", "--sub-ent-mult", "0.10",
    "--clip-coef", "0.15", "--target-kl", "0.02", "--gamma", "1.0", "--gae-lambda", "0.996",
    "--kl-anchor-coef", "0.0", "--shaping", "0.0",
    "--map-summary-dim", "48", "--tower-encoder-mode", "decoupled_v1", "--no-zero-critic-farm-p2-init",
    "--sim2real", "--wait1-only", "--disable-reserve", "--search-every", "0",
    "--no-dual-selfplay", "--v4-league-frac", "0", "--allow-hash-mismatch",
    "--num-envs", "512", "--rollout-steps", "256", "--ppo-epochs", "2", "--minibatches", "8",
)


def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _resolve_path(raw: str) -> Path:
    p = Path(raw)
    if p.is_absolute():
        return p
    return (REPO_ROOT / p) if (REPO_ROOT / p).exists() else (Path.cwd() / p if (Path.cwd() / p).exists() else REPO_ROOT / p)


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


def resolve_seed_pool() -> Dict[str, Path]:
    resolved, missing = {}, []
    for name, cands in SEED_POOL_SPECS:
        found = next((_resolve_path(r) for r in cands if _resolve_path(r).is_file()), None)
        if found is None:
            missing.append(f"{name} ({', '.join(cands)})")
        else:
            resolved[name] = found
    if missing:
        raise FileNotFoundError(f"Missing Cycle-0 seed checkpoint(s): {'; '.join(missing)}")
    return resolved


def validate_training_pool(maps_dir: str = "data/maps") -> Tuple[List[str], List[str], Dict[str, Any]]:
    if len(TRAIN_POOL_SLOTS) != 32 or len(UNIQUE_TRAIN_MAPS) != 24:
        raise RuntimeError(f"Expected 32 slots / 24 unique maps, got {len(TRAIN_POOL_SLOTS)} / {len(UNIQUE_TRAIN_MAPS)}.")
    if any(m not in POOL_RESERVE_SET for m in STRATEGIC_RESERVE_MAPS):
        raise ValueError("Strategic reserve map outside POOL_RESERVE_SET.")
    if any(m not in TRAIN_R14_SET for m in ("offside",) + LONG_ENDURANCE_MAPS + REMAINING_R14_PEERS):
        raise ValueError("In-pool map outside TRAIN_R14_SET.")
    audit = assert_zero_leakage(TRAIN_POOL_SLOTS, allow_held_out=False)
    return resolve_map_paths(TRAIN_POOL_SLOTS, maps_dir=maps_dir), resolve_map_paths(UNIQUE_TRAIN_MAPS, maps_dir=maps_dir), audit


def run_subprocess(cmd: Sequence[str], *, log_path: Optional[Path] = None, label: str = "") -> float:
    t0 = time.perf_counter()
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(f"\n[{_utc_now()}] CMD ({label}): {' '.join(cmd)}\n")
            fh.flush()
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
    payoff_json: Optional[Path] = None, fork_stages_json: str = "", fork_burnin: int = 12, save_every: int = 100,
    early_stop_wr: float = 0.0, early_stop_min_upd: int = 250, early_stop_streak: int = 50,
    log_file: Optional[Path] = None,
) -> List[str]:
    cmd: List[str] = [
        PY_EXE, "-m", "rl.train_v5", "--data-dir", data_dir, "--map-paths", *list(map_paths),
        "--save-dir", str(save_dir), "--run-name", run_name, "--init-ckpt", str(init_ckpt),
        "--league-dir", str(league_dir), "--league-frac", f"{float(league_frac):.4f}",
        "--pfsp-mode", pfsp_mode, "--pfsp-k-sim", str(int(pfsp_k_sim)), "--mode", str(int(mode)),
        "--updates", str(int(updates)), "--save-every", str(int(save_every)), "--seed", str(int(seed)),
        *UNIFIED_PPO_FLAGS,
    ]
    if payoff_json is not None:
        cmd.extend(["--payoff-json", str(payoff_json)])
    if fork_stages_json:
        cmd.extend(["--fork-stages-json", fork_stages_json, "--fork-match-map", "--fork-include-bots", "--fork-burnin", str(int(fork_burnin))])
    if float(early_stop_wr) > 0.0:
        cmd.extend(["--exploiter-early-stop-wr", f"{float(early_stop_wr):.4f}", "--exploiter-early-stop-min-upd", str(int(early_stop_min_upd)), "--exploiter-early-stop-streak", str(int(early_stop_streak))])
    if log_file is not None:
        cmd.extend(["--log-file", str(log_file)])
    return cmd


# =============================================================================
# League Pool Registry, Cap Enforcement (<= 24) & Nash-Adapt Prior JSON
# =============================================================================

def init_or_load_state(state_path: Path, seeds: Mapping[str, Path], warm_start: Path) -> Dict[str, Any]:
    if state_path.is_file():
        st = json.loads(state_path.read_text(encoding="utf-8"))
        st.setdefault("anchors", {}).update({nm: str(p) for nm, p in seeds.items()})
        return st
    return {
        "schema": "v5_multimap_league_state_v1", "created_utc": _utc_now(), "completed_cycle": 0,
        "main_latest": str(warm_start), "anchors": {nm: str(p) for nm, p in seeds.items()},
        "main_snaps": [], "promoted_exploiters": [], "known_offside_wrs": {}, "cycles": {},
    }


def active_pool_entries(state: Mapping[str, Any]) -> Dict[str, str]:
    out = {nm: str(state["anchors"][nm]) for nm in SEED_ANCHOR_NAMES if nm in state["anchors"]}
    for sn in state.get("main_snaps", [])[-MAX_MAIN_SNAPS:]:
        out[str(sn["name"])] = str(sn["path"])
    for ex in state.get("promoted_exploiters", []):
        out[str(ex["name"])] = str(ex["path"])
    return out


def enforce_pool_cap(state: Dict[str, Any]) -> List[str]:
    snaps = sorted(state.get("main_snaps", []), key=lambda x: int(x["cycle"]))[-MAX_MAIN_SNAPS:]
    state["main_snaps"] = snaps
    exp_cap = max(0, MAX_ACTIVE_POOL - len(SEED_ANCHOR_NAMES) - len(snaps))
    exps = list(state.get("promoted_exploiters", []))
    if len(exps) <= exp_cap:
        return []
    ranked = sorted(exps, key=lambda x: (float(x.get("threat_wr", 50.0)), int(x.get("cycle", 0))), reverse=True)
    state["promoted_exploiters"] = ranked[:exp_cap]
    return [str(x["name"]) for x in ranked[exp_cap:]]


def sync_league_dir(entries: Mapping[str, str], target_dir: Path) -> List[str]:
    target_dir.mkdir(parents=True, exist_ok=True)
    wanted = {f"{nm}.pt" for nm in entries}
    for old in target_dir.glob("*.pt"):
        if old.name not in wanted:
            old.unlink()
    for nm, src_str in sorted(entries.items()):
        src = Path(src_str)
        if not src.is_file():
            raise FileNotFoundError(f"Pool checkpoint missing for '{nm}': {src}")
        dst = target_dir / f"{nm}.pt"
        if not dst.is_file() or dst.stat().st_size != src.stat().st_size or dst.stat().st_mtime < src.stat().st_mtime:
            shutil.copy2(src, dst)
    return sorted(entries.keys())


def compute_main_prior_weights(state: Mapping[str, Any], cycle: int) -> Dict[str, float]:
    """0.25 fresh promoted exploiters | 0.50 S18 Nash exploiters + older hard attackers | 0.25 anchors + last 4 main snaps."""
    pool = active_pool_entries(state)
    exps = [e for e in state.get("promoted_exploiters", []) if str(e["name"]) in pool]
    fresh = [str(e["name"]) for e in exps if int(e.get("cycle", 0)) >= max(1, cycle - 1)]
    older = [str(e["name"]) for e in exps if str(e["name"]) not in fresh]
    hard = [nm for nm in S18_NASH_EXPLOITERS if nm in pool] + older
    rest = [nm for nm in pool if nm not in fresh and nm not in hard]
    buckets = [(0.25, fresh), (0.50, hard), (0.25, rest)]
    active_mass = sum(m for m, members in buckets if members)
    weights: Dict[str, float] = {}
    for m, members in buckets:
        if members:
            for nm in members:
                weights[nm] = (m / active_mass) / float(len(members))
    tot = sum(weights.values())
    return {nm: round(w / tot, 8) for nm, w in sorted(weights.items())}


def write_prior_payoff_json(
    pool_dir: Path, weights: Mapping[str, float], out_path: Path, known_attacker_wrs: Optional[Mapping[str, float]] = None,
) -> Path:
    names = sorted(weights.keys())
    matrix = {
        a: {
            b: {"wr_pct": round(max(1.0, min(99.0, 100.0 - float(known_attacker_wrs[b]))), 2) if (known_attacker_wrs and b in known_attacker_wrs) else 50.0}
            for b in names if b != a
        }
        for a in names
    }
    _write_json_atomic(out_path, {
        "schema": "v5_nash_payoff_v1", "generated_utc": _utc_now(),
        "checkpoints": [{"meta": {"label": nm, "path": str(pool_dir / f"{nm}.pt")}} for nm in names],
        "h2h": {"matrix": matrix, "nash": {"solver": "league_prior", "weights": dict(weights)}},
    })
    return out_path


# =============================================================================
# Isolated Subprocess H2H Worker (Lazy GPU/btdb_env Import ONLY Inside Worker)
# =============================================================================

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
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    s2r_mask = build_sim2real_obs_mask(int(V5_OBS_DIM), device, amp_dtype)
    offside_hash = str(btdb_env.sim_hash(data_dir, ["data/maps/offside.toml"]))
    cache: Dict[str, Tuple[Any, Dict[str, Any]]] = {}

    def _get(p_str: str) -> Tuple[Any, Dict[str, Any]]:
        k = str(Path(p_str).resolve())
        if k not in cache:
            cache[k] = _load_v5_for_eval(Path(p_str), device, amp_dtype, expected_sim_hash=offside_hash, allow_hash_mismatch=True)
        return cache[k]

    results: Dict[str, Any] = {}
    for pair in spec["pairs"]:
        m_a, meta_a = _get(pair["ckpt_a"])
        m_b, meta_b = _get(pair["ckpt_b"])
        kw = dict(
            model_a=m_a, model_b=m_b, data_dir=data_dir, map_paths=list(pair["map_paths"]),
            n_games=int(pair["n_games"]), batch_size=int(pair.get("batch_size", 120)),
            frame_skip=6, max_ticks=20000, greedy=False, sim2real_mask=s2r_mask, device=device, amp_dtype=amp_dtype,
            forbid_farm_a=bool(meta_a.get("forbid_farm", False)), forbid_farm_b=bool(meta_b.get("forbid_farm", False)),
            forbid_subbrf_farm_p2_a=bool(meta_a.get("forbid_subbrf_farm_p2", False)),
            forbid_subbrf_farm_p2_b=bool(meta_b.get("forbid_subbrf_farm_p2", False)),
            disable_reserve_a=bool(meta_a.get("disable_reserve", True)), disable_reserve_b=bool(meta_b.get("disable_reserve", True)),
            wait1_only_a=bool(meta_a.get("wait1_only", True)), wait1_only_b=bool(meta_b.get("wait1_only", True)),
            seed=int(pair.get("seed", 202601)),
        )
        try:
            res = evaluate_v5_h2h_pair(**kw, use_cuda_graph=(device.type == "cuda"))
        except RuntimeError:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            res = evaluate_v5_h2h_pair(**kw, use_cuda_graph=False)
        results[str(pair["label"])] = {
            "wr_pct": float(res["wr_pct"]),
            "wdl": f"{res['a_wins']}-{res['draws']}-{res['b_wins']}",
            "games": int(res["completed"]),
            "seat_skew_pp": float(res.get("seat_skew_pp", 0.0)),
            "paired_ci95_pct": (
                [float(res["paired_ci_lo_pct"]), float(res["paired_ci_hi_pct"])]
                if ("paired_ci_lo_pct" in res and "paired_ci_hi_pct" in res)
                else res.get("paired_ci95_pct")
            ),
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


# =============================================================================
# Step D Telemetry Extraction & Markdown Progress Scoreboard (NO Raw SPS!)
# =============================================================================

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
        "train_r14_mean_wr": float((tr.get("total") or {}).get("wr_pct", 0.0)),
        "train_r14_worst_map": str(tr.get("worst_map", "")),
        "train_r14_worst_wr": float(tr.get("worst_map_wr_pct", 0.0)),
        "long_maps": _group_telem(tr.get("per_map") or {}, LONG_ENDURANCE_MAPS),
        "ood9_mean_wr": float((o25.get("ood9") or {}).get("wr_pct", 0.0)),
        "ood25_mean_wr": float((o25.get("ood25") or o25.get("total") or {}).get("wr_pct", 0.0)),
        "ood25_worst_map": str(o25.get("worst_map", "")),
        "ood25_worst_wr": float(o25.get("worst_map_wr_pct", 0.0)),
        "ood_bc_bp": _group_telem(o25.get("per_map") or {}, ("bloon_circles", "battle_park")),
    }


def summarize_offside_eval(off_json: Mapping[str, Any]) -> Dict[str, Any]:
    mods = off_json.get("modules") or {}
    m1 = (mods.get("m1_farming_telemetry") or {}).get("pooled_full_games") or {}
    m2, m4 = mods.get("m2_bot_combat") or {}, mods.get("m4_v5_gauntlet") or {}
    return {
        "tier": str((off_json.get("config") or {}).get("tier", "fast")),
        "dfa_ref_wr": float((m2.get("dfa_ref") or {}).get("wr_pct", 0.0)),
        "r13_punisher_wr": float((m2.get("r13_punisher") or {}).get("wr_pct", 0.0)),
        "m4_mean_wr": float(m4.get("mean_score_pct", 0.0)),
        "max_20_plus": float(m1.get("max_20_plus", 0.0)),
        "peak_30_plus_r18": float(m1.get("peak_30_plus_r18", 0.0) or 0.0),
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


# =============================================================================
# Cycle Execution (Steps A, B, C, D)
# =============================================================================

def _train_and_gate_exploiter(
    *, role: str, cycle: int, init_ckpt: Path, target_dir: Path, pfsp_mode: str, pfsp_k_sim: int,
    main_ckpt: Path, slot_paths: Sequence[str], unique_paths: Sequence[str], args: argparse.Namespace,
    state: Dict[str, Any], ckpt_root: Path, c_ckpt_dir: Path, c_log_dir: Path, seed_off: int, campaign_log: Path,
) -> Tuple[Dict[str, Any], Optional[str]]:
    exp_dir = c_ckpt_dir / role
    exp_ckpt = exp_dir / "latest.pt"
    if not exp_ckpt.is_file():
        cmd = build_train_v5_cmd(
            run_name=f"{role}_c{cycle}", save_dir=exp_dir, init_ckpt=init_ckpt, map_paths=slot_paths,
            updates=args.exp_updates, mode=28, league_dir=target_dir, league_frac=1.0,
            pfsp_mode=pfsp_mode, pfsp_k_sim=pfsp_k_sim, seed=args.seed + cycle * 1000 + seed_off,
            data_dir=args.data_dir, fork_stages_json=(args.fork_stages_json if args.fork_exploiters else ""), save_every=100,
            early_stop_wr=0.94, early_stop_min_upd=250, early_stop_streak=50,
            log_file=c_log_dir / f"{role}.log",
        )
        dt = run_subprocess(cmd, label=f"c{cycle}:{role}")
        _log(f"[C{cycle} {role}] trained ({dt:.1f}s, init={init_ckpt.name})", campaign_log)
    lbl = f"{role}_c{cycle}"
    h2h = run_h2h_pairs_chunked(
        [{"label": lbl, "ckpt_a": str(exp_ckpt), "ckpt_b": str(main_ckpt), "map_paths": list(unique_paths),
          "n_games": args.exp_eval_games, "batch_size": 120, "seed": args.seed + cycle * 1000 + seed_off * 10}],
        work_dir=c_log_dir / "h2h", tag=role, data_dir=args.data_dir, log_file=campaign_log,
    )[lbl]
    promoted_name: Optional[str] = None
    if float(h2h["wr_pct"]) >= float(args.promote_wr_pct):
        dst = ckpt_root / "promoted" / f"{lbl}.pt"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(exp_ckpt, dst)
        state["promoted_exploiters"] = [e for e in state["promoted_exploiters"] if e["name"] != lbl]
        state["promoted_exploiters"].append({"name": lbl, "path": str(dst), "cycle": cycle, "role": role, "threat_wr": float(h2h["wr_pct"])})
        promoted_name = lbl
    _log(f"[C{cycle} {role}] vs main_c{cycle} (24-map {args.exp_eval_games}g): {h2h['wr_pct']:.2f}% ({h2h['wdl']}) -> {'PROMOTED' if promoted_name else 'skipped'}", campaign_log)
    return h2h, promoted_name


def run_cycle(
    cycle: int, *, args: argparse.Namespace, state: Dict[str, Any], seeds: Mapping[str, Path],
    slot_paths: Sequence[str], unique_paths: Sequence[str], ckpt_root: Path, log_root: Path,
    pool_dir: Path, campaign_log: Path,
) -> Dict[str, Any]:
    c_ckpt_dir, c_log_dir, state_path = ckpt_root / f"cycle_{cycle}", log_root / f"cycle_{cycle}", log_root / "state.json"
    c_ckpt_dir.mkdir(parents=True, exist_ok=True)
    c_log_dir.mkdir(parents=True, exist_ok=True)
    _log(f"================ CYCLE {cycle} START ================", campaign_log)
    enforce_pool_cap(state)
    sync_league_dir(active_pool_entries(state), pool_dir)

    # Step A: Main Unified (500u, mode=31, league_frac=0.70, nash_adapt, k_sim=6)
    main_ckpt = ckpt_root / f"main_c{cycle}.pt"
    if not main_ckpt.is_file():
        prior_json = write_prior_payoff_json(pool_dir, compute_main_prior_weights(state, cycle), c_log_dir / "main_prior_payoff.json", state.get("known_offside_wrs"))
        main_save = c_ckpt_dir / "main_unified"
        cmd_a = build_train_v5_cmd(
            run_name=f"main_unified_c{cycle}", save_dir=main_save, init_ckpt=Path(state["main_latest"]),
            map_paths=slot_paths, updates=args.main_updates, mode=31, league_dir=pool_dir, league_frac=0.70,
            pfsp_mode="nash_adapt", pfsp_k_sim=6, seed=args.seed + cycle * 1000 + 1, data_dir=args.data_dir,
            payoff_json=prior_json, fork_stages_json=args.fork_stages_json, save_every=100,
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
        _log(f"[C{cycle} Step A] main_unified done ({dt_a:.1f}s) -> {main_ckpt}", campaign_log)

    # Step B: exp_main (400u vs ONLY main_c{c}) + Step C: exp_league (400u, hard vs pool + main_c{c})
    exp_main_target = c_ckpt_dir / "exp_main_target"
    sync_league_dir({f"main_c{cycle}": str(main_ckpt)}, exp_main_target)
    h2h_b, prom_b = _train_and_gate_exploiter(
        role="exp_main", cycle=cycle, init_ckpt=main_ckpt, target_dir=exp_main_target, pfsp_mode="uniform", pfsp_k_sim=1,
        main_ckpt=main_ckpt, slot_paths=slot_paths, unique_paths=unique_paths, args=args, state=state,
        ckpt_root=ckpt_root, c_ckpt_dir=c_ckpt_dir, c_log_dir=c_log_dir, seed_off=2, campaign_log=campaign_log,
    )
    el_entries = {**active_pool_entries(state), f"main_c{cycle}": str(main_ckpt)}
    exp_league_targets = c_ckpt_dir / "exp_league_targets"
    sync_league_dir(el_entries, exp_league_targets)
    el_init = seeds["exp_farm18_cross"] if cycle % 3 == 1 else (seeds["offside_s18_rush_defender"] if cycle % 3 == 2 else main_ckpt)
    h2h_c, prom_c = _train_and_gate_exploiter(
        role="exp_league", cycle=cycle, init_ckpt=el_init, target_dir=exp_league_targets, pfsp_mode="hard", pfsp_k_sim=6,
        main_ckpt=main_ckpt, slot_paths=slot_paths, unique_paths=unique_paths, args=args, state=state,
        ckpt_root=ckpt_root, c_ckpt_dir=c_ckpt_dir, c_log_dir=c_log_dir, seed_off=3, campaign_log=campaign_log,
    )
    promoted = [p for p in (prom_b, prom_c) if p]
    evicted = enforce_pool_cap(state)
    sync_league_dir(active_pool_entries(state), pool_dir)
    _write_json_atomic(state_path, state)

    # Step D: Single-Model Unified Eval Gate (NO 5-Bot Mixture!)
    is_full = (cycle % 3 == 0) or bool(args.force_full_audit)
    ood_games, off_tier = (args.full_ood_games, "full") if is_full else (args.fast_ood_games, "fast")

    mm_json_p = c_log_dir / "eval_multimap.json"
    if not mm_json_p.is_file():
        run_subprocess(
            [PY_EXE, str(REPO_ROOT / "scripts" / "eval_r14_multimap_suite.py"), "--ckpts", f"main_c{cycle}={main_ckpt}",
             "--suites", "train_r14,ood25", "--ood-games", str(ood_games), "--batch-size", "128",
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

    offside_map = resolve_map_paths(["offside"], maps_dir=str(Path(args.data_dir) / "maps"))
    pool_pairs = [
        {"label": nm, "ckpt_a": str(p), "ckpt_b": str(main_ckpt), "map_paths": offside_map,
         "n_games": args.pool_h2h_games, "batch_size": 100, "seed": args.seed + cycle * 1000 + 100 + i}
        for i, (nm, p) in enumerate(sorted(active_pool_entries(state).items()))
    ]
    pool_h2h = run_h2h_pairs_chunked(pool_pairs, work_dir=c_log_dir / "h2h", tag="step_d2_pool_offside", data_dir=args.data_dir, log_file=campaign_log)
    known_wrs = {nm: round(float(r["wr_pct"]), 2) for nm, r in pool_h2h.items()}
    state["known_offside_wrs"] = known_wrs
    for ex in state["promoted_exploiters"]:
        if ex["name"] in known_wrs:
            ex["threat_wr"] = max(float(ex.get("threat_wr", 50.0)), float(known_wrs[ex["name"]]))
    known_worst = max(known_wrs, key=lambda k: known_wrs[k]) if known_wrs else ""
    known_max_wr = float(known_wrs.get(known_worst, 0.0))

    # D3: Every 3rd Cycle 3-Seed Best-Iterate Exploitability on SINGLE main_c{c}.pt
    audit_verdict: Optional[Dict[str, Any]] = None
    if is_full:
        eval_jobs: List[Dict[str, Any]] = []
        for s_i, (s_nm, s_init) in enumerate((("s1_main", main_ckpt), ("s2_cross", seeds["exp_farm18_cross"]), ("s3_rush", seeds["offside_s18_rush_defender"]))):
            s_dir = c_ckpt_dir / f"audit_{s_nm}"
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
                    eval_jobs.append({"label": f"{s_nm}:u{u}", "ckpt_a": str(it_p), "ckpt_b": str(main_ckpt),
                                      "map_paths": list(unique_paths), "n_games": args.audit_eval_games, "batch_size": 120,
                                      "seed": args.seed + cycle * 1000 + 700 + s_i * 10 + (u // 100)})
        audit_h2h = run_h2h_pairs_chunked(eval_jobs, work_dir=c_log_dir / "h2h", tag="step_d3_audit", data_dir=args.data_dir, log_file=campaign_log)
        fresh_wrs: Dict[str, Dict[str, float]] = {}
        for lbl, r in audit_h2h.items():
            sn, it = lbl.split(":", 1)
            fresh_wrs.setdefault(sn, {})[it] = round(float(r["wr_pct"]), 2)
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
        "known_pool_attacker_wrs": known_wrs, "audit_verdict": audit_verdict,
    }
    state["completed_cycle"] = cycle
    state["cycles"][str(cycle)] = rec
    _write_json_atomic(state_path, state)
    hist_p = log_root / "cycle_history.jsonl"
    with open(hist_p, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")
    history = [json.loads(ln) for ln in hist_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    (log_root / "progress.md").write_text(render_progress_md(history, state), encoding="utf-8")
    _log(f"================ CYCLE {cycle} COMPLETE ================", campaign_log)
    return rec


# =============================================================================
# CLI & Dry-Run Validator
# =============================================================================

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Continuous Multi-Map AlphaStar-Style Pure-RL League Orchestrator.")
    p.add_argument("--warm-start", type=str, default=DEFAULT_WARM_START)
    p.add_argument("--cycles", type=int, default=6)
    p.add_argument("--main-updates", type=int, default=500)
    p.add_argument("--exp-updates", type=int, default=400)
    p.add_argument("--promote-wr-pct", type=float, default=53.0)
    p.add_argument("--exp-eval-games", type=int, default=240)
    p.add_argument("--pool-h2h-games", type=int, default=100)
    p.add_argument("--audit-eval-games", type=int, default=200)
    p.add_argument("--fast-ood-games", type=int, default=20)
    p.add_argument("--full-ood-games", type=int, default=50)
    p.add_argument("--verdict-threshold-pct", type=float, default=68.0)
    p.add_argument("--fork-stages-json", type=str, default="")
    p.add_argument("--fork-match-map", action="store_true", default=True, help="Enforce map-slug-matched forking (always active when --fork-stages-json is set).")
    p.add_argument("--fork-exploiters", action="store_true", default=False, help="Also feed fork archive to league exploiters (default False = pure R1 exploiters; audit exploiters are always pure R1).")
    p.add_argument("--ckpt-root", type=str, default="checkpoints_multimap_league")
    p.add_argument("--log-root", type=str, default="logs/multimap_league")
    p.add_argument("--data-dir", type=str, default="data")
    p.add_argument("--seed", type=int, default=202600)
    p.add_argument("--force-full-audit", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--h2h-worker-json", type=str, default="")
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

    if args.dry_run:
        st_sim = init_or_load_state(log_root / "_nonexistent_dry_run_state.json", seeds, warm_start)
        prior_w = compute_main_prior_weights(st_sim, cycle=1)
        assert abs(sum(prior_w.values()) - 1.0) < 1e-6 and set(prior_w.keys()) == set(SEED_ANCHOR_NAMES)
        cmd_a = build_train_v5_cmd(
            run_name="main_unified_c1", save_dir=ckpt_root / "cycle_1" / "main_unified", init_ckpt=warm_start,
            map_paths=slot_paths, updates=args.main_updates, mode=31, league_dir=pool_dir, league_frac=0.70,
            pfsp_mode="nash_adapt", pfsp_k_sim=6, seed=args.seed + 1001, data_dir=args.data_dir,
            payoff_json=log_root / "cycle_1" / "main_prior_payoff.json", fork_stages_json=args.fork_stages_json,
        )
        cmd_b = build_train_v5_cmd(
            run_name="exp_main_c1", save_dir=ckpt_root / "cycle_1" / "exp_main", init_ckpt=ckpt_root / "main_c1.pt",
            map_paths=slot_paths, updates=args.exp_updates, mode=28, league_dir=ckpt_root / "cycle_1" / "exp_main_target",
            league_frac=1.0, pfsp_mode="uniform", pfsp_k_sim=1, seed=args.seed + 1002, data_dir=args.data_dir,
            fork_stages_json=args.fork_stages_json, early_stop_wr=0.94,
        )
        cmd_c = build_train_v5_cmd(
            run_name="exp_league_c1", save_dir=ckpt_root / "cycle_1" / "exp_league", init_ckpt=seeds["exp_farm18_cross"],
            map_paths=slot_paths, updates=args.exp_updates, mode=28, league_dir=ckpt_root / "cycle_1" / "exp_league_targets",
            league_frac=1.0, pfsp_mode="hard", pfsp_k_sim=6, seed=args.seed + 1003, data_dir=args.data_dir,
            fork_stages_json=args.fork_stages_json, early_stop_wr=0.94,
        )
        for nm_c, cl in (("main_unified", cmd_a), ("exp_main", cmd_b), ("exp_league", cmd_c)):
            assert "--forbid-subbrf-farm-p2" not in cl, f"{nm_c} must remain 100% unmasked"
            assert cl[cl.index("--kl-anchor-coef") + 1] == "0.0" and cl[cl.index("--shaping") + 1] == "0.0"
        print(json.dumps({
            "dry_run": "PASS", "btdb_env_imported": "btdb_env" in sys.modules,
            "seed_count": len(seeds), "seed_pool_verified": {k: str(v) for k, v in seeds.items()},
            "warm_start": str(warm_start), "train_pool_slots": leak_audit["total_slots"],
            "train_pool_unique_maps": leak_audit["unique_maps"], "ood25_leakage_count": len(leak_audit["offending_slugs"]),
            "offside_slots": leak_audit["offside_slots"], "cycle1_prior_weights": prior_w,
            "prior_weights_sum": round(sum(prior_w.values()), 8),
            "cli_checks": {"main_args": len(cmd_a), "exp_main_args": len(cmd_b), "exp_league_args": len(cmd_c)},
        }, indent=2))
        return 0

    campaign_log = log_root / "campaign.log"
    state = init_or_load_state(log_root / "state.json", seeds, warm_start)
    start_cycle = int(state.get("completed_cycle", 0)) + 1
    _log(f"Starting Multi-Map League: cycles={start_cycle}..{args.cycles} | slots={len(slot_paths)} (unique={len(unique_paths)}, ood25_leak=0) | warm_start={state['main_latest']}", campaign_log)
    for c in range(start_cycle, int(args.cycles) + 1):
        run_cycle(c, args=args, state=state, seeds=seeds, slot_paths=slot_paths, unique_paths=unique_paths,
                  ckpt_root=ckpt_root, log_root=log_root, pool_dir=pool_dir, campaign_log=campaign_log)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
