"""
Step 0.2 — High-Precision Spatial Policy Scoreboard & H2H Payoff Matrix.

Replaces noisy n=24 evals with a rigorous, reusable batched GPU evaluation harness:
  - Exact Wilson 95% confidence intervals for every win rate.
  - Full provenance logging (btdb_env.sim_hash(), SIM_PHYSICS_VERSION, V4_OBS_DIM, SPATIAL_FEAT_DIM,
    checkpoint metadata, exact game counts).
  - Rich per-bot metrics (WR% [lo%, hi%], Avg Round, R18+%, R25+%) and rollout action/board
    telemetry (% games with >=1 Farm, avg max Farms, Dart/Ace placements, SellFarm, Boosts, Sends).
  - Multi-checkpoint side-by-side comparison and optional mirror-balanced `--h2h` pairwise payoff matrix.

Usage:
  .venv/Scripts/python.exe scripts/eval_spatial_scoreboard.py --ckpt checkpoints_spatial_offside/best.pt --games 400
  .venv/Scripts/python.exe scripts/eval_spatial_scoreboard.py --ckpts a.pt b.pt --games 400 --h2h --out-json out/sb.json --out-md out/sb.md
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# Canonical 10-bot evaluation pool matching rl/train_spatial.py & crates/btdb-py/src/lib.rs
DEFAULT_BOT_POOL: List[str] = [
    "Grandmaster",
    "GreedyBot",
    "ProFarm",
    "FarmAllOut",
    "NFM",
    "HFI",
    "NFI",
    "TFW",
    "CBM",
    "NIV",
]

BOT_MODE_REGISTRY: Dict[str, Tuple[str, int]] = {
    "grandmaster": ("Grandmaster", 21),
    "gm": ("Grandmaster", 21),
    "greedybot": ("GreedyBot", 19),
    "greedy": ("GreedyBot", 19),
    "profarm": ("ProFarm", 5),
    "farmallout": ("FarmAllOut", 17),
    "fao": ("FarmAllOut", 17),
    "nfm": ("NFM", 9),
    "hfi": ("HFI", 12),
    "nfi": ("NFI", 6),
    "tfw": ("TFW", 7),
    "cbm": ("CBM", 11),
    "niv": ("NIV", 14),
    # Additional optional scripted opponents
    "macro": ("Macro", 1),
    "agro": ("Agro", 2),
    "bfw": ("BFW", 8),
    "bfs": ("BFS", 13),
    "hiv": ("HIV", 15),
}

SPATIAL_ACTION_NAMES: List[str] = [
    "Noop",
    "PlaceDart",
    "PlaceFarm",
    "PlaceAce",
    "UpgDartP1",
    "UpgDartP2",
    "UpgFarmP1",
    "UpgFarmP2",
    "UpgAceP1",
    "UpgAceP2",
    "SellFarm",
    "SellDart",
    "CollectBank",
    "CycleAcePath",
    "ActSMFC",
    "ActGZ",
    "TowerBoost",
    "BloonBoost",
    "Send_GrpRed",
    "Send_SpcBlue",
    "Send_GrpBlue",
    "Send_SpcPink",
    "Send_GrpGreen",
    "Send_SpcBlack",
    "Send_GrpYellow",
    "Send_SpcWhite",
    "Send_GrpPink",
    "Send_SpcLead",
    "Send_GrpWhite",
    "Send_GrpBlack",
    "Send_CamoLead",
    "Send_GrpZebra",
    "Send_RegRainbow",
    "Send_CamoRegRainbow",
    "Send_FCCeram",
    "Send_MOAB",
    "Send_FCMOAB",
    "Send_BFB",
    "Send_FCBFB",
    "Send_ZOMG",
    "Send_FCZOMG",
    "SpikesGoal",
    "SpikesMid",
    "SellAce",
    "ToggleDartTarget",
    "Send_GrpRainbow",
]


def wilson_ci(successes: float, n: int, z: float = 1.959963984540054) -> Tuple[float, float, float]:
    """
    Exact Wilson score interval (default 95%, z=1.959964) returned as fractions in [0.0, 1.0]:
    `(point_estimate, lo, hi)`. Supports half-credit draws (`successes = wins + 0.5 * draws`).
    """
    if n <= 0:
        return 0.0, 0.0, 1.0
    p = max(0.0, min(1.0, float(successes) / float(n)))
    z2 = z * z
    nf = float(n)
    denom = 1.0 + z2 / nf
    center = (p + z2 / (2.0 * nf)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * nf)) / nf)) / denom
    return p, max(0.0, center - margin), min(1.0, center + margin)


def two_proportion_z(k1: float, n1: int, k2: float, n2: int) -> float:
    """Two-proportion z-statistic comparing k1/n1 vs k2/n2."""
    if n1 <= 0 or n2 <= 0:
        return 0.0
    p1 = float(k1) / float(n1)
    p2 = float(k2) / float(n2)
    p_pool = (float(k1) + float(k2)) / float(n1 + n2)
    se = math.sqrt(max(p_pool * (1.0 - p_pool) * (1.0 / float(n1) + 1.0 / float(n2)), 0.0))
    return (p1 - p2) / se if se > 1e-12 else 0.0


def bootstrap_nash_ci(
    matrix: Dict[str, Dict[str, Any]],
    labels: Sequence[str],
    n_boot: int = 1000,
    seed: int = 0,
) -> Dict[str, Any]:
    """
    Parametric multinomial bootstrap 95% confidence intervals over Nash equilibrium weights
    and game value from a pairwise H2H matrix with `(a_wins, draws, b_wins, completed)`.
    """
    from scripts.eval_v5_scoreboard import solve_zero_sum_nash

    M = len(labels)
    if M == 0:
        return {"n_boot": int(n_boot), "seed": int(seed), "weights_ci95": {}, "game_value_ci95": [0.0, 0.0]}
    if M == 1:
        return {
            "n_boot": int(n_boot),
            "seed": int(seed),
            "weights_ci95": {labels[0]: [1.0, 1.0]},
            "game_value_ci95": [0.0, 0.0],
        }

    rng = np.random.default_rng(int(seed))
    pair_samples: Dict[Tuple[int, int], np.ndarray] = {}
    for i in range(M):
        for j in range(i + 1, M):
            cell = matrix.get(labels[i], {}).get(labels[j], {})
            comp = int(cell.get("completed", 0))
            if comp > 0 and "a_wins" in cell and "b_wins" in cell:
                aw = max(0, int(cell.get("a_wins", 0)))
                dr = max(0, int(cell.get("draws", 0)))
                bw = max(0, int(cell.get("b_wins", 0)))
                tot = max(aw + dr + bw, 1)
                probs = np.array([aw / tot, dr / tot, bw / tot], dtype=np.float64)
                probs /= probs.sum()
                draws_m = rng.multinomial(comp, probs, size=int(n_boot))
                wr_b = (draws_m[:, 0] + 0.5 * draws_m[:, 1]) / float(comp)
                pair_samples[(i, j)] = 2.0 * wr_b - 1.0
            else:
                wr = float(cell.get("wr_pct", 50.0)) / 100.0
                pair_samples[(i, j)] = np.full((int(n_boot),), 2.0 * wr - 1.0, dtype=np.float64)

    w_boot = np.zeros((int(n_boot), M), dtype=np.float64)
    gv_boot = np.zeros((int(n_boot),), dtype=np.float64)
    A_b = np.zeros((M, M), dtype=np.float64)
    for b in range(int(n_boot)):
        A_b.fill(0.0)
        for (i, j), arr in pair_samples.items():
            v = float(arr[b])
            A_b[i, j] = v
            A_b[j, i] = -v
        w_sol, gv_sol, _, _ = solve_zero_sum_nash(A_b)
        w_boot[b] = w_sol
        gv_boot[b] = gv_sol

    weights_ci95: Dict[str, List[float]] = {}
    for i, lb in enumerate(labels):
        lo, hi = np.percentile(w_boot[:, i], [2.5, 97.5])
        weights_ci95[lb] = [round(float(lo), 6), round(float(hi), 6)]
    gv_lo, gv_hi = np.percentile(gv_boot, [2.5, 97.5])
    return {
        "n_boot": int(n_boot),
        "seed": int(seed),
        "weights_ci95": weights_ci95,
        "game_value_ci95": [round(float(gv_lo), 6), round(float(gv_hi), 6)],
    }


def resolve_bots(bots_arg: str) -> List[Tuple[str, int]]:
    """Parses comma-separated bot names into canonical `(label, env_mode)` pairs."""
    out: List[Tuple[str, int]] = []
    seen = set()
    for raw in bots_arg.split(","):
        key = raw.strip().lower()
        if not key:
            continue
        if key not in BOT_MODE_REGISTRY:
            valid = ", ".join(DEFAULT_BOT_POOL)
            raise ValueError(f"Unknown bot '{raw.strip()}'. Valid defaults: {valid}")
        label, mode = BOT_MODE_REGISTRY[key]
        if label not in seen:
            seen.add(label)
            out.append((label, mode))
    if not out:
        raise ValueError("Bot list is empty.")
    return out


def _build_sim2real_mask(obs_dim: int, device: Any, dtype: Any) -> Any:
    """Builds exact partial-observability sim2real mask dynamically for any V4 obs_dim."""
    import torch

    try:
        from rl.train_spatial import build_sim2real_obs_mask  # type: ignore[attr-defined]
        return build_sim2real_obs_mask(obs_dim, device, dtype)
    except Exception:
        pass
    try:
        from rl.train_ppo import build_sim2real_obs_mask
        return build_sim2real_obs_mask(obs_dim, device, dtype)
    except Exception:
        pass
    m = torch.ones((obs_dim,), dtype=dtype, device=device)
    for idx in (3, 4, 16, 17, 27):
        if idx < obs_dim:
            m[idx] = 0.0
    for s in range(24):
        base = 508 + s * 12
        for off in (8, 10, 11):
            if base + off < obs_dim:
                m[base + off] = 0.0
    return m


def _extract_ckpt_meta(path: Path, ckpt: dict, model: Any) -> Dict[str, Any]:
    tag = (
        ckpt.get("tag")
        or ckpt.get("run_tag")
        or ckpt.get("run_name")
        or ckpt.get("phase")
        or ckpt.get("arch", "v4_spatial")
    )
    return {
        "path": str(path),
        "label": path.stem,
        "update": int(ckpt.get("update", -1)),
        "tag": str(tag),
        "arch": str(ckpt.get("arch", "v4_spatial")),
        "critic_arch": str(getattr(model, "critic_arch", ckpt.get("critic_arch", "detached_linear"))),
        "vf_loss": str(getattr(model, "vf_loss", ckpt.get("vf_loss", "mse"))),
        "sim2real": bool(ckpt.get("sim2real", False)),
        "seed": int(ckpt.get("seed", 0)),
        "obs_dim": int(getattr(model, "obs_dim", ckpt.get("obs_dim", -1))),
        "num_types": int(getattr(model, "num_types", ckpt.get("num_types", -1))),
        "hidden": int(getattr(model, "hidden", ckpt.get("hidden", -1))),
        "gru_dim": int(getattr(model, "gru_dim", ckpt.get("gru_dim", -1))),
        "ptr_dim": int(getattr(model, "ptr_dim", ckpt.get("ptr_dim", -1))),
    }


def _dedupe_labels(metas: List[Dict[str, Any]]) -> None:
    """Ensures unique short labels when multiple checkpoints share the same filename stem."""
    counts: Dict[str, int] = {}
    for m in metas:
        counts[m["label"]] = counts.get(m["label"], 0) + 1
    for m in metas:
        if counts[m["label"]] > 1:
            p = Path(m["path"])
            m["label"] = f"{p.parent.name}/{p.stem}"


def _load_model_for_eval(
    path: Path,
    device: Any,
    amp_dtype: Any,
    expected_obs_dim: int,
    expected_sim_hash: str = "",
    allow_hash_mismatch: bool = False,
) -> Tuple[Any, Dict[str, Any]]:
    from rl.train_spatial import load_spatial_model

    model, ckpt = load_spatial_model(
        str(path),
        device,
        expected_sim_hash=expected_sim_hash,
        allow_hash_mismatch=allow_hash_mismatch,
    )
    model_obs_dim = int(getattr(model, "obs_dim", ckpt.get("obs_dim", expected_obs_dim)))
    if model_obs_dim != expected_obs_dim:
        raise RuntimeError(
            f"Checkpoint {path} has obs_dim={model_obs_dim}, but btdb_env.V4_OBS_DIM={expected_obs_dim}."
        )
    model = model.to(device=device, dtype=amp_dtype).eval()
    if device.type == "cuda" and hasattr(model, "gru"):
        model.gru.flatten_parameters()
    if device.type == "cuda" and getattr(model, "critic_gru", None) is not None:
        model.critic_gru.flatten_parameters()
    meta = _extract_ckpt_meta(path, ckpt, model)
    return model, meta


def _outcome_summary_fields(wins: int, draws: int, losses: int) -> Dict[str, Any]:
    """Computes W-D-L, (W + 0.5*D)/N win rate + Wilson 95% CI, and decisive WR W/(W+L)."""
    completed = int(wins) + int(draws) + int(losses)
    decisive = int(wins) + int(losses)
    wr, lo, hi = wilson_ci(wins + 0.5 * draws, completed)
    dec_wr_pct: Optional[float] = round(100.0 * float(wins) / float(decisive), 3) if decisive > 0 else None
    return {
        "completed": int(completed),
        "wdl": f"{int(wins)}-{int(draws)}-{int(losses)}",
        "decisive_games": int(decisive),
        "wr_pct": round(100.0 * wr, 3),
        "ci_lo_pct": round(100.0 * lo, 3),
        "ci_hi_pct": round(100.0 * hi, 3),
        "decisive_wr_pct": dec_wr_pct,
    }


def _fmt_decisive_wr(val: Optional[float], wins: int, losses: int) -> str:
    if val is None:
        dec = int(wins) + int(losses)
        if dec <= 0:
            return "—"
        val = 100.0 * float(wins) / float(dec)
    return f"{float(val):5.1f}%"


def _resolve_sim2real_header(cfg: Dict[str, Any], checkpoints: Sequence[Dict[str, Any]]) -> str:
    """Returns truthful display string for Eval Config `sim2real=...` header."""
    if cfg.get("sim2real", False):
        return "True"
    if cfg.get("per_ckpt_sim2real", False):
        eff_flags = [
            bool(c.get("meta", {}).get("eval_sim2real", c.get("meta", {}).get("sim2real", False)))
            for c in checkpoints
        ]
        if eff_flags and all(eff_flags):
            return "True (per_ckpt_sim2real=True)"
        if eff_flags and not any(eff_flags):
            return "False (per_ckpt_sim2real=True)"
        return "per_ckpt (mixed)"
    return "False"


def _summarize_bot_telemetry(
    wins: int,
    draws: int,
    losses: int,
    rounds_list: List[int],
    game_stats: Dict[str, List[float]],
    action_hist: np.ndarray,
    total_steps: int,
) -> Dict[str, Any]:
    out_m = _outcome_summary_fields(wins, draws, losses)
    completed = out_m["completed"]
    r_arr = np.asarray(rounds_list, dtype=np.float64) if rounds_list else np.zeros(1, dtype=np.float64)

    def _mean(key: str) -> float:
        vals = game_stats[key]
        return float(np.mean(vals)) if vals else 0.0

    farm_games = sum(1 for x in game_stats["farm_places"] if x >= 1.0)
    pct_games_with_farm = 100.0 * farm_games / max(completed, 1)
    r18_pct = 100.0 * float(np.sum(r_arr >= 18.0)) / max(completed, 1) if completed > 0 else 0.0
    r25_pct = 100.0 * float(np.sum(r_arr >= 25.0)) / max(completed, 1) if completed > 0 else 0.0
    noop_pct = 100.0 * float(action_hist[0]) / max(total_steps, 1)

    act_dict: Dict[str, int] = {}
    for idx, cnt in enumerate(action_hist.tolist()):
        if cnt > 0:
            name = SPATIAL_ACTION_NAMES[idx] if idx < len(SPATIAL_ACTION_NAMES) else f"Act_{idx}"
            act_dict[name] = int(cnt)

    return {
        "completed": int(completed),
        "wins": int(wins),
        "draws": int(draws),
        "losses": int(losses),
        "wdl": out_m["wdl"],
        "decisive_games": out_m["decisive_games"],
        "wr_pct": out_m["wr_pct"],
        "ci_lo_pct": out_m["ci_lo_pct"],
        "ci_hi_pct": out_m["ci_hi_pct"],
        "decisive_wr_pct": out_m["decisive_wr_pct"],
        "avg_round": round(float(np.mean(r_arr)) if completed > 0 else 0.0, 3),
        "median_round": round(float(np.median(r_arr)) if completed > 0 else 0.0, 2),
        "max_round": int(np.max(r_arr)) if completed > 0 else 0,
        "r18_pct": round(r18_pct, 2),
        "r25_pct": round(r25_pct, 2),
        "pct_games_with_farm": round(pct_games_with_farm, 2),
        "avg_max_farms": round(_mean("max_farms"), 3),
        "avg_farm_places": round(_mean("farm_places"), 3),
        "avg_dart_places": round(_mean("dart_places"), 3),
        "avg_ace_places": round(_mean("ace_places"), 3),
        "avg_sell_farm": round(_mean("sell_farm"), 3),
        "avg_sell_dart": round(_mean("sell_dart"), 3),
        "avg_sell_ace": round(_mean("sell_ace"), 3),
        "avg_tower_boost": round(_mean("tower_boost"), 3),
        "avg_bloon_boost": round(_mean("bloon_boost"), 3),
        "avg_boosts": round(_mean("tower_boost") + _mean("bloon_boost"), 3),
        "avg_sends": round(_mean("sends"), 3),
        "avg_smfc": round(_mean("smfc"), 3),
        "avg_gz": round(_mean("gz"), 3),
        "avg_spikes": round(_mean("spikes"), 3),
        "noop_pct": round(noop_pct, 2),
        "total_steps": int(total_steps),
        "action_counts": act_dict,
    }


def evaluate_vs_bot(
    model: Any,
    data_dir: str,
    map_paths: List[str],
    bot_mode: int,
    n_games: int,
    batch_size: int,
    frame_skip: int,
    max_ticks: int,
    greedy: bool,
    sim2real_mask: Optional[Any],
    device: Any,
    amp_dtype: Any,
    seed: int = 0,
) -> Dict[str, Any]:
    """
    Runs `n_games` unbiased synchronous-wave games against scripted bot `bot_mode`
    in batched GPU mode, collecting exact win-rate CI and per-game action/board telemetry.
    """
    import torch
    import btdb_env
    from rl.train_spatial import _make_bit_masks_64, act_spatial_batch, apply_sim2real_obs_mask

    v4_obs_dim = int(btdb_env.V4_OBS_DIM)
    num_types = int(btdb_env.SPATIAL_NUM_TYPES)
    eff_batch = max(1, min(int(batch_size), int(n_games)))

    env_seed = (int(seed) * 1000003 + int(bot_mode) * 97 + 1) & 0xFFFFFFFFFFFFFFFF
    env = btdb_env.VecOffsideEnv(
        data_dir, eff_batch, frame_skip, max_ticks, bot_mode, 0.0, False, map_paths, 0, True, False, env_seed
    )
    bit_masks_64 = _make_bit_masks_64(device)
    with torch.no_grad():
        sp_table = torch.from_numpy(env.map_spatial_table()).to(device, dtype=amp_dtype)
        k_table = model.encode_coarse_table(sp_table)

    obs_np = np.empty((eff_batch, v4_obs_dim), dtype=np.uint16)
    tmask_np = np.empty((eff_batch, num_types), dtype=np.bool_)
    mids_np = np.empty((eff_batch,), dtype=np.int64)
    rew_np = np.empty((eff_batch,), dtype=np.float32)
    done_np = np.empty((eff_batch,), dtype=np.float32)
    rnd_np = np.empty((eff_batch,), dtype=np.int32)
    win_np = np.empty((eff_batch,), dtype=np.int32)

    wins = 0
    draws = 0
    losses = 0
    rounds_list: List[int] = []
    game_stats: Dict[str, List[float]] = {
        k: []
        for k in (
            "farm_places",
            "max_farms",
            "dart_places",
            "ace_places",
            "sell_farm",
            "sell_dart",
            "sell_ace",
            "tower_boost",
            "bloon_boost",
            "sends",
            "smfc",
            "gz",
            "spikes",
        )
    }
    action_hist = np.zeros((num_types,), dtype=np.int64)
    total_steps = 0
    max_steps = (max_ticks // max(frame_skip, 1)) + 10
    remaining = int(n_games)

    with torch.no_grad():
        while remaining > 0:
            take = min(eff_batch, remaining)
            env.reset_spatial_into_bf16(obs_np, tmask_np, None, map_ids=mids_np)
            h = model.init_hidden(eff_batch, device, dtype=amp_dtype)

            # Slots >= take are marked finished immediately so only `0..take-1` are counted (zero length bias)
            finished = np.zeros(eff_batch, dtype=bool)
            if take < eff_batch:
                finished[take:] = True

            cur_farms = np.zeros(eff_batch, dtype=np.int32)
            max_farms = np.zeros(eff_batch, dtype=np.int32)
            farm_places = np.zeros(eff_batch, dtype=np.int32)
            dart_places = np.zeros(eff_batch, dtype=np.int32)
            ace_places = np.zeros(eff_batch, dtype=np.int32)
            sell_farm = np.zeros(eff_batch, dtype=np.int32)
            sell_dart = np.zeros(eff_batch, dtype=np.int32)
            sell_ace = np.zeros(eff_batch, dtype=np.int32)
            tower_boost = np.zeros(eff_batch, dtype=np.int32)
            bloon_boost = np.zeros(eff_batch, dtype=np.int32)
            sends = np.zeros(eff_batch, dtype=np.int32)
            smfc = np.zeros(eff_batch, dtype=np.int32)
            gz = np.zeros(eff_batch, dtype=np.int32)
            spikes = np.zeros(eff_batch, dtype=np.int32)

            for _ in range(max_steps):
                obs_g = torch.from_numpy(obs_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
                if sim2real_mask is not None:
                    obs_g = apply_sim2real_obs_mask(obs_g, sim2real_mask)
                tm_g = torch.from_numpy(tmask_np).to(device, non_blocking=True)
                mi_g = torch.from_numpy(mids_np).to(device, non_blocking=True)

                at_np, ac_np, af_np, _, _, _, _, _, h, _, _ = act_spatial_batch(
                    model,
                    env,
                    0,
                    None,
                    obs_g,
                    tm_g,
                    None,
                    mi_g,
                    k_table,
                    h,
                    bit_masks_64,
                    greedy=greedy,
                    amp_dtype=amp_dtype,
                )

                active = ~finished
                if active.any():
                    a_act = at_np[active]
                    total_steps += int(a_act.size)
                    action_hist += np.bincount(a_act, minlength=num_types)

                    is_dart = active & (at_np == 1)
                    is_farm = active & (at_np == 2)
                    is_ace = active & (at_np == 3)
                    is_sf = active & (at_np == 10)
                    is_sd = active & (at_np == 11)
                    is_sa = active & (at_np == 43)
                    is_smfc = active & (at_np == 14)
                    is_gz = active & (at_np == 15)
                    is_tb = active & (at_np == 16)
                    is_bb = active & (at_np == 17)
                    is_send = active & (((at_np >= 18) & (at_np <= 40)) | (at_np == 45))
                    is_spk = active & ((at_np == 41) | (at_np == 42))

                    dart_places += is_dart
                    farm_places += is_farm
                    ace_places += is_ace
                    sell_farm += is_sf
                    sell_dart += is_sd
                    sell_ace += is_sa
                    smfc += is_smfc
                    gz += is_gz
                    tower_boost += is_tb
                    bloon_boost += is_bb
                    sends += is_send
                    spikes += is_spk

                    cur_farms += is_farm.astype(np.int32)
                    cur_farms = np.maximum(0, cur_farms - is_sf.astype(np.int32))
                    np.maximum(max_farms, cur_farms, out=max_farms)

                env.step_spatial_into_bf16(
                    at_np,
                    ac_np,
                    af_np,
                    None,
                    None,
                    None,
                    obs_np,
                    tmask_np,
                    None,
                    rew_np,
                    done_np,
                    rnd_np,
                    win_np,
                    map_ids=mids_np,
                )

                done_mask = done_np > 0.5
                if done_mask.any():
                    just_done = done_mask & (~finished)
                    if just_done.any():
                        for i in np.flatnonzero(just_done):
                            finished[i] = True
                            rounds_list.append(int(rnd_np[i]))
                            wc = int(win_np[i])
                            if wc > 0:
                                wins += 1
                            elif wc < 0:
                                losses += 1
                            else:
                                draws += 1
                            game_stats["farm_places"].append(float(farm_places[i]))
                            game_stats["max_farms"].append(float(max_farms[i]))
                            game_stats["dart_places"].append(float(dart_places[i]))
                            game_stats["ace_places"].append(float(ace_places[i]))
                            game_stats["sell_farm"].append(float(sell_farm[i]))
                            game_stats["sell_dart"].append(float(sell_dart[i]))
                            game_stats["sell_ace"].append(float(sell_ace[i]))
                            game_stats["tower_boost"].append(float(tower_boost[i]))
                            game_stats["bloon_boost"].append(float(bloon_boost[i]))
                            game_stats["sends"].append(float(sends[i]))
                            game_stats["smfc"].append(float(smfc[i]))
                            game_stats["gz"].append(float(gz[i]))
                            game_stats["spikes"].append(float(spikes[i]))
                    h[:, torch.from_numpy(done_mask).to(device), :] = 0.0

                if finished.all():
                    break

            remaining -= take

    return _summarize_bot_telemetry(wins, draws, losses, rounds_list, game_stats, action_hist, total_steps)


def evaluate_h2h_half(
    model_p0: Any,
    model_p1: Any,
    data_dir: str,
    map_paths: List[str],
    n_games: int,
    batch_size: int,
    frame_skip: int,
    max_ticks: int,
    greedy: bool,
    sim2real_mask: Optional[Any],
    device: Any,
    amp_dtype: Any,
    seed: int = 0,
    sim2real_mask_p0: Optional[Any] = None,
    sim2real_mask_p1: Optional[Any] = None,
) -> Dict[str, Any]:
    """Runs `n_games` batched GPU matches with `model_p0` as P0 vs `model_p1` as P1."""
    import torch
    import btdb_env
    from rl.train_spatial import _make_bit_masks_64, act_spatial_batch, apply_sim2real_obs_mask

    if n_games <= 0:
        return {"completed": 0, "p0_wins": 0, "draws": 0, "p1_wins": 0, "rounds": []}

    v4_obs_dim = int(btdb_env.V4_OBS_DIM)
    num_types = int(btdb_env.SPATIAL_NUM_TYPES)
    eff_batch = max(1, min(int(batch_size), int(n_games)))

    env = btdb_env.VecOffsideEnv(
        data_dir, eff_batch, frame_skip, max_ticks, 0, 0.0, False, map_paths, 0, True, False, int(seed) & 0xFFFFFFFFFFFFFFFF
    )
    bit_masks_64 = _make_bit_masks_64(device)
    with torch.no_grad():
        sp_table = torch.from_numpy(env.map_spatial_table()).to(device, dtype=amp_dtype)
        k_table0 = model_p0.encode_coarse_table(sp_table)
        k_table1 = model_p1.encode_coarse_table(sp_table)

    obs0_np = np.empty((eff_batch, v4_obs_dim), dtype=np.uint16)
    tm0_np = np.empty((eff_batch, num_types), dtype=np.bool_)
    obs1_np = np.empty((eff_batch, v4_obs_dim), dtype=np.uint16)
    tm1_np = np.empty((eff_batch, num_types), dtype=np.bool_)
    mids_np = np.empty((eff_batch,), dtype=np.int64)
    rew_np = np.empty((eff_batch,), dtype=np.float32)
    done_np = np.empty((eff_batch,), dtype=np.float32)
    rnd_np = np.empty((eff_batch,), dtype=np.int32)
    win_np = np.empty((eff_batch,), dtype=np.int32)

    p0_wins = 0
    draws = 0
    p1_wins = 0
    rounds_list: List[int] = []
    max_steps = (max_ticks // max(frame_skip, 1)) + 10
    remaining = int(n_games)

    with torch.no_grad():
        while remaining > 0:
            take = min(eff_batch, remaining)
            env.reset_spatial_into_bf16(
                obs0_np, tm0_np, None, obs_p1=obs1_np, type_mask_p1=tm1_np, map_ids=mids_np
            )
            h0 = model_p0.init_hidden(eff_batch, device, dtype=amp_dtype)
            h1 = model_p1.init_hidden(eff_batch, device, dtype=amp_dtype)

            finished = np.zeros(eff_batch, dtype=bool)
            if take < eff_batch:
                finished[take:] = True

            mask0 = sim2real_mask_p0 if sim2real_mask_p0 is not None else sim2real_mask
            mask1 = sim2real_mask_p1 if sim2real_mask_p1 is not None else sim2real_mask
            for _ in range(max_steps):
                o0_g = torch.from_numpy(obs0_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
                o1_g = torch.from_numpy(obs1_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
                if mask0 is not None:
                    o0_g = apply_sim2real_obs_mask(o0_g, mask0)
                if mask1 is not None:
                    o1_g = apply_sim2real_obs_mask(o1_g, mask1)
                tm0_g = torch.from_numpy(tm0_np).to(device, non_blocking=True)
                tm1_g = torch.from_numpy(tm1_np).to(device, non_blocking=True)
                mi_g = torch.from_numpy(mids_np).to(device, non_blocking=True)

                at0, ac0, af0, _, _, _, _, _, h0, _, _ = act_spatial_batch(
                    model_p0, env, 0, None, o0_g, tm0_g, None, mi_g, k_table0, h0, bit_masks_64,
                    greedy=greedy, amp_dtype=amp_dtype,
                )
                at1, ac1, af1, _, _, _, _, _, h1, _, _ = act_spatial_batch(
                    model_p1, env, 1, None, o1_g, tm1_g, None, mi_g, k_table1, h1, bit_masks_64,
                    greedy=greedy, amp_dtype=amp_dtype,
                )

                env.step_spatial_into_bf16(
                    at0, ac0, af0,
                    at1, ac1, af1,
                    obs0_np, tm0_np, None, rew_np, done_np, rnd_np, win_np,
                    obs_p1=obs1_np, type_mask_p1=tm1_np, map_ids=mids_np,
                )

                done_mask = done_np > 0.5
                if done_mask.any():
                    just_done = done_mask & (~finished)
                    if just_done.any():
                        for i in np.flatnonzero(just_done):
                            finished[i] = True
                            rounds_list.append(int(rnd_np[i]))
                            wc = int(win_np[i])
                            if wc > 0:
                                p0_wins += 1
                            elif wc < 0:
                                p1_wins += 1
                            else:
                                draws += 1
                    d_gpu = torch.from_numpy(done_mask).to(device)
                    h0[:, d_gpu, :] = 0.0
                    h1[:, d_gpu, :] = 0.0

                if finished.all():
                    break

            remaining -= take

    return {
        "completed": p0_wins + draws + p1_wins,
        "p0_wins": p0_wins,
        "draws": draws,
        "p1_wins": p1_wins,
        "rounds": rounds_list,
    }


def evaluate_h2h_pair(
    model_a: Any,
    model_b: Any,
    data_dir: str,
    map_paths: List[str],
    n_games: int,
    batch_size: int,
    frame_skip: int,
    max_ticks: int,
    greedy: bool,
    sim2real_mask: Optional[Any],
    device: Any,
    amp_dtype: Any,
    seed: int = 0,
    sim2real_mask_a: Optional[Any] = None,
    sim2real_mask_b: Optional[Any] = None,
) -> Dict[str, Any]:
    """Mirror-balanced H2H: `n_games // 2` as (A=P0, B=P1) + `n_games - n_games // 2` swapped."""
    n_ab = n_games // 2
    n_ba = n_games - n_ab
    seed_ab = (int(seed) * 1000003 + 17) & 0xFFFFFFFFFFFFFFFF
    seed_ba = (int(seed) * 1000003 + 31) & 0xFFFFFFFFFFFFFFFF
    ab = evaluate_h2h_half(
        model_a, model_b, data_dir, map_paths, n_ab, batch_size, frame_skip, max_ticks,
        greedy, sim2real_mask, device, amp_dtype, seed=seed_ab,
        sim2real_mask_p0=sim2real_mask_a, sim2real_mask_p1=sim2real_mask_b,
    )
    ba = evaluate_h2h_half(
        model_b, model_a, data_dir, map_paths, n_ba, batch_size, frame_skip, max_ticks,
        greedy, sim2real_mask, device, amp_dtype, seed=seed_ba,
        sim2real_mask_p0=sim2real_mask_b, sim2real_mask_p1=sim2real_mask_a,
    )
    a_wins = ab["p0_wins"] + ba["p1_wins"]
    b_wins = ab["p1_wins"] + ba["p0_wins"]
    draws = ab["draws"] + ba["draws"]
    out_m = _outcome_summary_fields(a_wins, draws, b_wins)
    completed = out_m["completed"]
    a_p0_eff = ab["p0_wins"] + 0.5 * ab["draws"]
    a_p1_eff = ba["p1_wins"] + 0.5 * ba["draws"]
    wr_p0, _, _ = wilson_ci(a_p0_eff, ab["completed"])
    wr_p1, _, _ = wilson_ci(a_p1_eff, ba["completed"])
    seat_skew_pp = round(100.0 * (wr_p0 - wr_p1), 2)
    seat_skew_z = round(two_proportion_z(a_p0_eff, ab["completed"], a_p1_eff, ba["completed"]), 3)
    all_r = ab["rounds"] + ba["rounds"]
    r_arr = np.asarray(all_r, dtype=np.float64) if all_r else np.zeros(1, dtype=np.float64)
    return {
        "completed": int(completed),
        "a_wins": int(a_wins),
        "draws": int(draws),
        "b_wins": int(b_wins),
        "wdl": out_m["wdl"],
        "decisive_games": out_m["decisive_games"],
        "wr_pct": out_m["wr_pct"],
        "ci_lo_pct": out_m["ci_lo_pct"],
        "ci_hi_pct": out_m["ci_hi_pct"],
        "decisive_wr_pct": out_m["decisive_wr_pct"],
        "a_as_p0_wr_pct": round(100.0 * wr_p0, 2),
        "a_as_p1_wr_pct": round(100.0 * wr_p1, 2),
        "seat_skew_pp": seat_skew_pp,
        "seat_skew_z": seat_skew_z,
        "ab_completed": int(ab["completed"]),
        "ab_p0_eff_wins": float(a_p0_eff),
        "ba_completed": int(ba["completed"]),
        "ba_p0_eff_wins": float(ba["p0_wins"] + 0.5 * ba["draws"]),
        "avg_round": round(float(np.mean(r_arr)) if completed > 0 else 0.0, 2),
        "r18_pct": round(100.0 * float(np.sum(r_arr >= 18.0)) / max(completed, 1), 2) if completed > 0 else 0.0,
        "r25_pct": round(100.0 * float(np.sum(r_arr >= 25.0)) / max(completed, 1), 2) if completed > 0 else 0.0,
    }


def _aggregate_bot_results(per_bot: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    if not per_bot:
        return {}
    wins = sum(r["wins"] for r in per_bot.values())
    draws = sum(r["draws"] for r in per_bot.values())
    losses = sum(r["losses"] for r in per_bot.values())
    out_m = _outcome_summary_fields(wins, draws, losses)
    macro_wr = float(np.mean([r["wr_pct"] for r in per_bot.values()]))
    avg_round = float(np.mean([r["avg_round"] for r in per_bot.values()]))
    return {
        "completed": int(out_m["completed"]),
        "wins": int(wins),
        "draws": int(draws),
        "losses": int(losses),
        "wdl": out_m["wdl"],
        "decisive_games": out_m["decisive_games"],
        "macro_wr_pct": round(macro_wr, 3),
        "pooled_wr_pct": out_m["wr_pct"],
        "pooled_ci_lo_pct": out_m["ci_lo_pct"],
        "pooled_ci_hi_pct": out_m["ci_hi_pct"],
        "pooled_decisive_wr_pct": out_m["decisive_wr_pct"],
        "macro_avg_round": round(avg_round, 3),
        "macro_r18_pct": round(float(np.mean([r["r18_pct"] for r in per_bot.values()])), 2),
        "macro_r25_pct": round(float(np.mean([r["r25_pct"] for r in per_bot.values()])), 2),
        "macro_pct_games_with_farm": round(float(np.mean([r["pct_games_with_farm"] for r in per_bot.values()])), 2),
        "macro_avg_max_farms": round(float(np.mean([r["avg_max_farms"] for r in per_bot.values()])), 3),
        "macro_avg_dart_places": round(float(np.mean([r["avg_dart_places"] for r in per_bot.values()])), 3),
        "macro_avg_ace_places": round(float(np.mean([r["avg_ace_places"] for r in per_bot.values()])), 3),
        "macro_avg_sell_farm": round(float(np.mean([r["avg_sell_farm"] for r in per_bot.values()])), 3),
        "macro_avg_boosts": round(float(np.mean([r["avg_boosts"] for r in per_bot.values()])), 3),
    }


def render_markdown(report: Dict[str, Any]) -> str:
    env_meta = report["env"]
    cfg = report["config"]
    s2r_header = _resolve_sim2real_header(cfg, report.get("checkpoints", []))
    lines: List[str] = []
    lines.append("# Spatial Policy Evaluation Scoreboard")
    lines.append("")
    lines.append(
        f"- **Timestamp (UTC):** `{report['timestamp_utc']}` | **Elapsed:** `{report['elapsed_s']:.1f}s`"
    )
    lines.append(
        f"- **Sim Provenance:** `sim_hash={env_meta['sim_hash'][:16]}...` | "
        f"`SIM_PHYSICS_VERSION={env_meta['sim_physics_version']}` | "
        f"`V4_OBS_DIM={env_meta['v4_obs_dim']}` | `SPATIAL_FEAT_DIM={env_meta['spatial_feat_dim']}`"
    )
    lines.append(
        f"- **Eval Config:** `games={cfg['games']}` | `frame_skip={cfg['frame_skip']}` | "
        f"`max_ticks={cfg['max_ticks']}` | `greedy={cfg['greedy']}` | `sim2real={s2r_header}` | "
        f"`maps={','.join(cfg['map_paths'])}`"
    )
    lines.append("")

    # Per-checkpoint detailed tables
    for entry in report["checkpoints"]:
        meta = entry["meta"]
        bots = entry.get("bots", {})
        agg = entry.get("aggregate", {})
        eff_s2r = bool(meta.get("eval_sim2real", cfg.get("sim2real", False) or meta.get("sim2real", False)))
        lines.append(
            f"## Checkpoint: `{meta['label']}` (upd={meta['update']}, tag=`{meta['tag']}`, "
            f"obs={meta['obs_dim']}, sim2real={eff_s2r})"
        )
        lines.append("")
        if not bots:
            lines.append("_Bot suite skipped (`--skip-bots`)._")
            lines.append("")
            continue
        lines.append(
            "| Opponent | N | W-D-L | WR% (W+0.5D)/N [95% Wilson CI] | DecWR% W/(W+L) | Avg R | R18+% | R25+% | Farm% | MaxFarms | Darts | Aces | SellF | Boosts | Sends |"
        )
        lines.append(
            "| :--- | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
        )
        for bname, r in bots.items():
            wdl_str = r.get("wdl") or f"{r['wins']}-{r['draws']}-{r['losses']}"
            ci_str = f"**{r['wr_pct']:5.1f}%** [{r['ci_lo_pct']:4.1f}%, {r['ci_hi_pct']:4.1f}%]"
            dec_str = _fmt_decisive_wr(r.get("decisive_wr_pct"), r["wins"], r["losses"])
            lines.append(
                f"| {bname} | {r['completed']} | {wdl_str} | {ci_str} | {dec_str} | {r['avg_round']:.1f} | "
                f"{r['r18_pct']:.1f}% | {r['r25_pct']:.1f}% | {r['pct_games_with_farm']:.1f}% | "
                f"{r['avg_max_farms']:.2f} | {r['avg_dart_places']:.2f} | {r['avg_ace_places']:.2f} | "
                f"{r['avg_sell_farm']:.2f} | {r['avg_boosts']:.2f} | {r['avg_sends']:.1f} |"
            )
        if agg:
            wdl_str = agg.get("wdl") or f"{agg['wins']}-{agg['draws']}-{agg['losses']}"
            ci_str = f"**{agg['pooled_wr_pct']:5.1f}%** [{agg['pooled_ci_lo_pct']:4.1f}%, {agg['pooled_ci_hi_pct']:4.1f}%]"
            dec_str = _fmt_decisive_wr(agg.get("pooled_decisive_wr_pct"), agg["wins"], agg["losses"])
            lines.append(
                f"| **ALL (Pooled / Macro {agg['macro_wr_pct']:.1f}%)** | {agg['completed']} | {wdl_str} | {ci_str} | {dec_str} | "
                f"{agg['macro_avg_round']:.1f} | {agg['macro_r18_pct']:.1f}% | {agg['macro_r25_pct']:.1f}% | "
                f"{agg['macro_pct_games_with_farm']:.1f}% | {agg['macro_avg_max_farms']:.2f} | "
                f"{agg['macro_avg_dart_places']:.2f} | {agg['macro_avg_ace_places']:.2f} | "
                f"{agg['macro_avg_sell_farm']:.2f} | {agg['macro_avg_boosts']:.2f} | - |"
            )
        lines.append("")

    # Multi-checkpoint comparison summary
    ckpts = report["checkpoints"]
    if len(ckpts) >= 2 and all(c.get("bots") for c in ckpts):
        bot_names = list(ckpts[0]["bots"].keys())
        lines.append("## Multi-Checkpoint Comparison ((W+0.5D)/N WR% [95% Wilson CI] | W-D-L | DecWR% W/(W+L))")
        lines.append("")
        hdr = "| Checkpoint (upd) | Pooled W-D-L | Pooled (W+0.5D)/N | Pooled DecWR% | " + " | ".join(bot_names) + " |"
        sep = "| :--- | :---: | :---: | ---: | " + " | ".join([":---:"] * len(bot_names)) + " |"
        lines.append(hdr)
        lines.append(sep)
        for entry in ckpts:
            m = entry["meta"]
            agg = entry["aggregate"]
            agg_wdl = agg.get("wdl") or f"{agg['wins']}-{agg['draws']}-{agg['losses']}"
            agg_dec = _fmt_decisive_wr(agg.get("pooled_decisive_wr_pct"), agg["wins"], agg["losses"]).strip()
            row = [
                f"`{m['label']}` ({m['update']})",
                agg_wdl,
                f"**{agg['pooled_wr_pct']:.1f}%** [{agg['pooled_ci_lo_pct']:.1f}-{agg['pooled_ci_hi_pct']:.1f}]",
                agg_dec,
            ]
            for bn in bot_names:
                r = entry["bots"][bn]
                row.append(f"{r['wr_pct']:.1f}% [{r['ci_lo_pct']:.1f}-{r['ci_hi_pct']:.1f}]")
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")

    # H2H Payoff Matrix
    h2h = report.get("h2h")
    if h2h and h2h.get("matrix"):
        labels = [c["meta"]["label"] for c in ckpts]
        mat = h2h["matrix"]
        lines.append(
            f"## Mirror-Balanced H2H Payoff Matrix (`N={h2h['games_per_pair']}` games/pair, "
            f"row vs col: `(W+0.5D)/N` [95% CI], `W-D-L`, `DecWR W/(W+L)`)"
        )
        lines.append("")
        lines.append("| Row \\ Col | " + " | ".join(f"`{lb}`" for lb in labels) + " |")
        lines.append("| :--- | " + " | ".join([":---:"] * len(labels)) + " |")
        for i, row_lb in enumerate(labels):
            cells = []
            for j, col_lb in enumerate(labels):
                if i == j:
                    cells.append("—")
                else:
                    c = mat[row_lb][col_lb]
                    aw = int(c.get("a_wins", 0))
                    dr = int(c.get("draws", 0))
                    bw = int(c.get("b_wins", 0))
                    wdl_str = c.get("wdl") or f"{aw}-{dr}-{bw}"
                    dec_str = _fmt_decisive_wr(c.get("decisive_wr_pct"), aw, bw).strip()
                    cells.append(
                        f"**{c['wr_pct']:.1f}%** [{c['ci_lo_pct']:.1f}-{c['ci_hi_pct']:.1f}] "
                        f"({wdl_str}, dec {dec_str})"
                    )
            lines.append(f"| `{row_lb}` | " + " | ".join(cells) + " |")
        lines.append("")
        sk = h2h.get("seat_skew")
        if sk:
            lines.append(
                f"- **Aggregate Seat Skew (P0 vs P1):** P0 WR=`{sk['p0_wr_pct']:.2f}%`, "
                f"P1 WR=`{sk['p1_wr_pct']:.2f}%`, skew=`{sk['skew_pp']:+.2f}pp` (`z={sk['z']:+.2f}`, N=`{sk['total_games']}`)"
            )
            lines.append("")
        nash = h2h.get("nash")
        if nash and nash.get("weights"):
            gv_ci = nash.get("bootstrap_ci", {}).get("game_value_ci95", [0.0, 0.0])
            lines.append(
                f"### Exact Zero-Sum Maximin Nash Equilibrium (`solver={nash['solver']}`, "
                f"`game_val={nash['game_value']:+.4f}` [{gv_ci[0]:+.4f}, {gv_ci[1]:+.4f}], `max_expl={nash['max_exploitability']:.6f}`)"
            )
            lines.append("")
            lines.append("| Strategy | Nash Weight% [95% Boot CI] | Expected WR% vs Nash |")
            lines.append("| :--- | :---: | ---: |")
            w_map = nash["weights"]
            ci_map = nash.get("bootstrap_ci", {}).get("weights_ci95", {})
            ev_map = nash.get("expected_wr_vs_nash_pct", {})
            for lb in labels:
                wp = 100.0 * float(w_map.get(lb, 0.0))
                wlo, whi = ci_map.get(lb, [0.0, 0.0])
                ev = float(ev_map.get(lb, 50.0))
                lines.append(f"| `{lb}` | **{wp:5.1f}%** [{100.0*wlo:4.1f}%, {100.0*whi:4.1f}%] | {ev:5.1f}% |")
            lines.append("")

    return "\n".join(lines)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="High-Precision Spatial Policy Scoreboard with Wilson 95% CIs, telemetry, and H2H matrix."
    )
    p.add_argument("--ckpt", action="append", default=[], help="Checkpoint path (repeatable)")
    p.add_argument("--ckpts", nargs="+", default=[], help="One or more checkpoint paths for comparison / H2H")
    p.add_argument("--games", type=int, default=400, help="Games per bot per checkpoint (default: 400)")
    p.add_argument("--batch-size", type=int, default=256, help="Concurrent VecOffsideEnv batch size (default: 256)")
    p.add_argument(
        "--bots",
        type=str,
        default=",".join(DEFAULT_BOT_POOL),
        help=f"Comma-separated bot list (default: {','.join(DEFAULT_BOT_POOL)})",
    )
    p.add_argument("--h2h", action="store_true", help="Run mirror-balanced pairwise H2H payoff matrix when 2+ checkpoints are given")
    p.add_argument("--h2h-games", type=int, default=0, help="Mirror-balanced games per H2H pair (default: --games)")
    p.add_argument("--skip-bots", action="store_true", help="Skip scripted bot suite (useful with --h2h)")
    p.add_argument("--frame-skip", type=int, default=6, help="Sim ticks per RL step (default: 6)")
    p.add_argument("--max-ticks", type=int, default=20000, help="Max sim ticks per game (default: 20000)")
    p.add_argument("--greedy", action="store_true", help="Use deterministic argmax policy (default: stochastic)")
    p.add_argument("--data-dir", type=str, default="data", help="Path to game config data directory (default: data)")
    p.add_argument("--map-path", type=str, default="data/maps/offside.toml", help="Map TOML path (comma-separated for multi-map)")
    p.add_argument("--sim2real", action="store_true", help="Apply real-BTDB1 partial-observability mask to all checkpoints")
    p.add_argument("--per-ckpt-sim2real", action="store_true", help="Apply sim2real obs mask per checkpoint based on its saved `sim2real` metadata")
    p.add_argument("--allow-hash-mismatch", action="store_true", help="Warn instead of erroring when checkpoint sim_hash differs from current simulator")
    p.add_argument("--seed", type=int, default=0, help="Random seed for stochastic evaluation (default: 0)")
    p.add_argument("--device", type=str, default="auto", choices=("auto", "cuda", "cpu"), help="Compute device")
    p.add_argument("--out-json", type=str, default="", help="Optional path to save full JSON report")
    p.add_argument("--out-md", type=str, default="", help="Optional path to save Markdown report")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    ckpt_paths_raw = list(args.ckpt) + list(args.ckpts)
    if not ckpt_paths_raw:
        raise SystemExit("Error: provide at least one checkpoint via --ckpt or --ckpts.")

    ckpt_paths: List[Path] = []
    for raw in ckpt_paths_raw:
        p = Path(raw)
        if not p.exists():
            raise SystemExit(f"Error: checkpoint not found: {p}")
        ckpt_paths.append(p)

    bots = [] if args.skip_bots else resolve_bots(args.bots)
    map_paths = [m.strip() for m in args.map_path.split(",") if m.strip()]
    if not map_paths:
        raise SystemExit("Error: --map-path must specify at least one map TOML.")

    import torch
    import btdb_env

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    v4_obs_dim = int(btdb_env.V4_OBS_DIM)
    spatial_feat_dim = int(btdb_env.SPATIAL_FEAT_DIM)
    sim_phys_ver = str(getattr(btdb_env, "SIM_PHYSICS_VERSION", "unknown"))
    sim_hash_val = str(btdb_env.sim_hash(args.data_dir, map_paths))
    base_sim2real_mask = (
        _build_sim2real_mask(v4_obs_dim, device, amp_dtype)
        if (args.sim2real or args.per_ckpt_sim2real)
        else None
    )

    t0 = time.perf_counter()
    models: List[Any] = []
    metas: List[Dict[str, Any]] = []
    for p in ckpt_paths:
        m, meta = _load_model_for_eval(
            p, device, amp_dtype, v4_obs_dim,
            expected_sim_hash=sim_hash_val,
            allow_hash_mismatch=bool(args.allow_hash_mismatch),
        )
        models.append(m)
        metas.append(meta)
    _dedupe_labels(metas)

    ckpt_masks: List[Optional[Any]] = [
        base_sim2real_mask if (args.sim2real or (args.per_ckpt_sim2real and m.get("sim2real", False))) else None
        for m in metas
    ]
    for m, mask in zip(metas, ckpt_masks):
        m["eval_sim2real"] = bool(mask is not None)

    ckpt_reports: List[Dict[str, Any]] = []
    for idx, (model, meta) in enumerate(zip(models, metas)):
        per_bot: Dict[str, Dict[str, Any]] = {}
        if bots:
            print(
                f"[EVAL {idx + 1}/{len(models)}] {meta['label']} (upd={meta['update']}, tag={meta['tag']}, "
                f"s2r_mask={ckpt_masks[idx] is not None}) across {len(bots)} bots x {args.games} games...",
                file=sys.stderr,
                flush=True,
            )
            for bname, bmode in bots:
                res = evaluate_vs_bot(
                    model=model,
                    data_dir=args.data_dir,
                    map_paths=map_paths,
                    bot_mode=bmode,
                    n_games=args.games,
                    batch_size=args.batch_size,
                    frame_skip=args.frame_skip,
                    max_ticks=args.max_ticks,
                    greedy=args.greedy,
                    sim2real_mask=ckpt_masks[idx],
                    device=device,
                    amp_dtype=amp_dtype,
                    seed=int(args.seed) + idx * 1009,
                )
                per_bot[bname] = res
                print(
                    f"  -> {bname:12s}: {res['wdl']:>11s} | (W+0.5D)/N={res['wr_pct']:5.1f}% "
                    f"[{res['ci_lo_pct']:4.1f}%, {res['ci_hi_pct']:4.1f}%] "
                    f"| DecWR={_fmt_decisive_wr(res['decisive_wr_pct'], res['wins'], res['losses']).strip():>5s} "
                    f"| R={res['avg_round']:.1f} | Farm={res['pct_games_with_farm']:.0f}% (max {res['avg_max_farms']:.2f})",
                    file=sys.stderr,
                    flush=True,
                )
        ckpt_reports.append(
            {
                "meta": meta,
                "bots": per_bot,
                "aggregate": _aggregate_bot_results(per_bot),
            }
        )

    h2h_section: Optional[Dict[str, Any]] = None
    if args.h2h:
        if len(models) < 2:
            print("[WARN] --h2h requested with fewer than 2 checkpoints; skipping H2H matrix.", file=sys.stderr)
        else:
            h2h_games = args.h2h_games if args.h2h_games > 0 else args.games
            labels = [m["label"] for m in metas]
            matrix: Dict[str, Dict[str, Any]] = {lb: {} for lb in labels}
            pairs_summary: List[Dict[str, Any]] = []
            print(
                f"[H2H] Running mirror-balanced matrix ({len(models)} ckpts, {h2h_games} games/pair)...",
                file=sys.stderr,
                flush=True,
            )
            for i in range(len(models)):
                for j in range(i + 1, len(models)):
                    res_ij = evaluate_h2h_pair(
                        models[i],
                        models[j],
                        args.data_dir,
                        map_paths,
                        h2h_games,
                        args.batch_size,
                        args.frame_skip,
                        args.max_ticks,
                        args.greedy,
                        None,
                        device,
                        amp_dtype,
                        seed=int(args.seed) + i * 1009 + j * 37,
                        sim2real_mask_a=ckpt_masks[i],
                        sim2real_mask_b=ckpt_masks[j],
                    )
                    # Exact mirror entry for (j vs i)
                    out_ji = _outcome_summary_fields(res_ij["b_wins"], res_ij["draws"], res_ij["a_wins"])
                    j_p0_wr = round(100.0 - res_ij["a_as_p1_wr_pct"], 2)
                    j_p1_wr = round(100.0 - res_ij["a_as_p0_wr_pct"], 2)
                    res_ji = {
                        "completed": res_ij["completed"],
                        "a_wins": res_ij["b_wins"],
                        "draws": res_ij["draws"],
                        "b_wins": res_ij["a_wins"],
                        "wdl": out_ji["wdl"],
                        "decisive_games": out_ji["decisive_games"],
                        "wr_pct": out_ji["wr_pct"],
                        "ci_lo_pct": out_ji["ci_lo_pct"],
                        "ci_hi_pct": out_ji["ci_hi_pct"],
                        "decisive_wr_pct": out_ji["decisive_wr_pct"],
                        "a_as_p0_wr_pct": j_p0_wr,
                        "a_as_p1_wr_pct": j_p1_wr,
                        "seat_skew_pp": round(j_p0_wr - j_p1_wr, 2),
                        "seat_skew_z": res_ij["seat_skew_z"],
                        "avg_round": res_ij["avg_round"],
                        "r18_pct": res_ij["r18_pct"],
                        "r25_pct": res_ij["r25_pct"],
                    }
                    matrix[labels[i]][labels[j]] = res_ij
                    matrix[labels[j]][labels[i]] = res_ji
                    pairs_summary.append({"a": labels[i], "b": labels[j], **res_ij})
                    dec_ij = _fmt_decisive_wr(res_ij["decisive_wr_pct"], res_ij["a_wins"], res_ij["b_wins"]).strip()
                    print(
                        f"  -> {labels[i]} vs {labels[j]}: {res_ij['wdl']} | (W+0.5D)/N={res_ij['wr_pct']:5.1f}% "
                        f"[{res_ij['ci_lo_pct']:4.1f}%, {res_ij['ci_hi_pct']:4.1f}%] | DecWR={dec_ij} "
                        f"(P0={res_ij['a_as_p0_wr_pct']:.1f}%, P1={res_ij['a_as_p1_wr_pct']:.1f}%, "
                        f"skew={res_ij['seat_skew_pp']:+.1f}pp z={res_ij['seat_skew_z']:+.2f})",
                        file=sys.stderr,
                        flush=True,
                    )
            from scripts.eval_v5_scoreboard import solve_zero_sum_nash

            tot_games = sum(int(p["ab_completed"]) + int(p["ba_completed"]) for p in pairs_summary)
            tot_p0_eff = sum(float(p["ab_p0_eff_wins"]) + float(p["ba_p0_eff_wins"]) for p in pairs_summary)
            p0_agg_wr = 100.0 * tot_p0_eff / max(tot_games, 1)
            agg_z = (tot_p0_eff - 0.5 * tot_games) / (0.5 * math.sqrt(tot_games)) if tot_games > 0 else 0.0
            seat_skew_agg = {
                "total_games": int(tot_games),
                "p0_wr_pct": round(p0_agg_wr, 3),
                "p1_wr_pct": round(100.0 - p0_agg_wr, 3),
                "skew_pp": round(2.0 * (p0_agg_wr - 50.0), 3),
                "z": round(float(agg_z), 3),
            }
            M = len(models)
            A_mat = np.zeros((M, M), dtype=np.float64)
            for i in range(M):
                for j in range(M):
                    if i != j:
                        A_mat[i, j] = (float(matrix[labels[i]][labels[j]]["wr_pct"]) - 50.0) / 50.0
            nash_w, nash_val, nash_expl, nash_solver = solve_zero_sum_nash(A_mat)
            exp_payoff_vs_nash = A_mat @ nash_w
            boot_ci = bootstrap_nash_ci(matrix, labels, n_boot=1000, seed=int(args.seed))
            nash_summary = {
                "solver": nash_solver,
                "game_value": round(float(nash_val), 6),
                "max_exploitability": round(float(nash_expl), 6),
                "weights": {lb: round(float(w), 6) for lb, w in zip(labels, nash_w.tolist())},
                "expected_wr_vs_nash_pct": {
                    lb: round(50.0 + 50.0 * float(ev), 3) for lb, ev in zip(labels, exp_payoff_vs_nash.tolist())
                },
                "bootstrap_ci": boot_ci,
            }
            h2h_section = {
                "games_per_pair": int(h2h_games),
                "matrix": matrix,
                "pairs": pairs_summary,
                "seat_skew": seat_skew_agg,
                "nash": nash_summary,
            }

    elapsed = time.perf_counter() - t0
    eff_s2r_flags = [bool(m.get("eval_sim2real", False)) for m in metas]
    effective_sim2real: Any = (
        True if (eff_s2r_flags and all(eff_s2r_flags))
        else (False if (eff_s2r_flags and not any(eff_s2r_flags)) else "mixed")
    )
    report: Dict[str, Any] = {
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_s": round(elapsed, 2),
        "env": {
            "sim_hash": sim_hash_val,
            "sim_physics_version": sim_phys_ver,
            "v4_obs_dim": v4_obs_dim,
            "spatial_feat_dim": spatial_feat_dim,
            "spatial_num_types": int(btdb_env.SPATIAL_NUM_TYPES),
            "v4_mask_version": str(getattr(btdb_env, "V4_MASK_VERSION", "unknown")),
            "device": str(device),
            "dtype": str(amp_dtype),
        },
        "config": {
            "games": int(args.games),
            "batch_size": int(args.batch_size),
            "bots": [b[0] for b in bots],
            "frame_skip": int(args.frame_skip),
            "max_ticks": int(args.max_ticks),
            "greedy": bool(args.greedy),
            "sim2real": bool(args.sim2real),
            "per_ckpt_sim2real": bool(args.per_ckpt_sim2real),
            "effective_sim2real": effective_sim2real,
            "seed": int(args.seed),
            "data_dir": args.data_dir,
            "map_paths": map_paths,
            "h2h": bool(args.h2h),
        },
        "checkpoints": ckpt_reports,
        "h2h": h2h_section,
    }

    md = render_markdown(report)
    print(md)

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[SAVED] JSON -> {out_p}", file=sys.stderr)

    if args.out_md:
        out_m = Path(args.out_md)
        out_m.parent.mkdir(parents=True, exist_ok=True)
        out_m.write_text(md, encoding="utf-8")
        print(f"[SAVED] Markdown -> {out_m}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
