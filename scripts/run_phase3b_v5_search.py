"""
Phase 3B: V5 Semi-MDP (`Multi-Wait`) + Inline Gumbel CRN Search + 25% Zero-Leakage
Episode-Split `v2026.4` Neural-Only Forks (`scripts/run_phase3b_v5_search.py`).

Hard Rules:
  - Frozen simulator (`sim_hash = f27207811e27c047313f4a43ca43daf1e2b7b95996af71b18ce0527c1ccd1abc`,
    `btdb-sim-v2026.4-parity`).
  - Pure RL + inline Gumbel CRN search ONLY (`--shaping 0.0`, zero artificial reward shaping,
    no logit hacks, zero `baked_W` in training).
  - Zero-leakage episode-split `v2026.4` archives ONLY:
      * Train: `data/fork_archives/offside_v2026_4_r16_28_train.btdbarch`
      * Eval:  `data/fork_archives/offside_v2026_4_r16_28_eval.btdbarch`
  - Reports `W-D-L` and `(W + 0.5*D)/N` with paired-by-seed bootstrap 95% CIs (5,000 resamples).

Stages:
  - Stage 2 (Training): Continue from `checkpoints_phase3a/v5_multiwait/latest.pt`
      into `checkpoints_phase3b/v5_mw_search_fork25/` with isolated per-run league
      `checkpoints_phase3b/v5_pool/` seeded with `v5_multiwait.pt` & `v5_wait1.pt`.
  - Stage 3 (Comprehensive Eval on 200 fresh unused matched seeds `100001..100200`):
      1. 10-Bot Gauntlet (`200` games/bot = `2,000` games)
      2. V5 Progression H2H (`400` mirrored games each: vs `v5_multiwait`, `v5_wait1`)
      3. Cross-Architecture H2H vs Mature V4 Champions (`400` mirrored games each via
         `step_mixed_v4_v5_into_bf16`: `v4_macro_v1`, `c2_a_lam095`, `c3_t256_fork25`, `baked_W`)
      4. Held-Out Episode-Split `R16-R28` Fork Eval (`200` stratified base snaps x 2 seats =
         `400` mirrored games each: vs `v5_multiwait`, `c3_t256_fork25`)

Writes:
  - `logs/phase3b_v5_search/train_v5_3b.log`
  - `logs/phase3b_v5_search/scorecard.md`
  - `logs/phase3b_v5_search/scorecard.json`
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import btdb_env
from rl.train_spatial import (
    SPATIAL_NUM_TYPES,
    V4_OBS_DIM,
    act_spatial_batch,
    apply_sim2real_obs_mask as apply_v4_sim2real,
    build_sim2real_obs_mask as build_v4_sim2real_mask,
    load_spatial_model,
)
from rl.train_v5 import (
    NUM_TOWER_SLOTS,
    OWN_TOWERS_END,
    OWN_TOWERS_START,
    TOWER_FEAT_DIM,
    V5_NUM_PTR_TYPES,
    V5_NUM_TYPES,
    V5_OBS_DIM,
    v5_obs_to_v4_obs,
    V5_ORACLE_K_DEFAULT,
    V5_P1_COMPACT_DIM,
    _make_bit_masks_16,
    _make_bit_masks_24,
    _make_bit_masks_64,
    _make_v5_swap_cols,
    act_v5_batch,
    apply_sim2real_obs_mask as apply_v5_sim2real,
    build_sim2real_obs_mask as build_v5_sim2real_mask,
    load_v5_model,
    reconstruct_v5_p1_from_compact,
)
from scripts.build_fork_archive import load_fork_archive
from scripts.eval_v5_scoreboard import BOT_MODE_REGISTRY, DEFAULT_BOT_POOL

# Historical Phase 3B ran on v2026.4; accept both historical v2026.4 and current v2026.5 parity hashes.
HISTORICAL_SIM_HASH_V2026_4 = "f27207811e27c047313f4a43ca43daf1e2b7b95996af71b18ce0527c1ccd1abc"
EXPECTED_SIM_HASH = "1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7"
ACCEPTED_SIM_HASHES = {HISTORICAL_SIM_HASH_V2026_4, EXPECTED_SIM_HASH}
ACCEPTED_PHYSICS_VERSIONS = {"btdb-sim-v2026.4-parity", "btdb-sim-v2026.5-parity"}
EXPECTED_PHYSICS_VERSION = "btdb-sim-v2026.5-parity"

TRAIN_FORK_ARCHIVE = REPO_ROOT / "data" / "fork_archives" / "offside_v2026_4_r16_28_train.btdbarch"
EVAL_FORK_ARCHIVE = REPO_ROOT / "data" / "fork_archives" / "offside_v2026_4_r16_28_eval.btdbarch"

PHASE3A_MULTIWAIT = REPO_ROOT / "checkpoints_phase3a" / "v5_multiwait" / "latest.pt"
PHASE3A_WAIT1 = REPO_ROOT / "checkpoints_phase3a" / "v5_wait1" / "latest.pt"

V4_BENCHMARKS: List[Tuple[str, str, bool]] = [
    ("v4_macro_v1", "checkpoints_macro_v1/v4_macro_v1/spatial_latest.pt", True),
    ("c2_a_lam095", "checkpoints_phase2_c2/c2_a_lam095/spatial_latest.pt", True),
    ("c3_t256_fork25", "checkpoints_phase2_c3/c3_t256_fork25/spatial_latest.pt", True),
    ("baked_W (bench)", "checkpoints_step0/v4_bc_weighted_baked.pt", True),
]

EVAL_SEEDS: List[int] = list(range(100001, 100201))  # 200 fresh unused matched seeds
BOOT_RESAMPLES = 5000
FRAME_SKIP = 6
MAX_TICKS_R1 = 20000
MAX_TICKS_FORK = 36000


def bootstrap_paired_seed_ci(
    seed_scores: np.ndarray,
    n_resamples: int = BOOT_RESAMPLES,
    boot_seed: int = 20263001,
) -> Tuple[float, float, float]:
    """
    Paired-by-seed nonparametric bootstrap 95% CI over `seed_scores` (shape `(N_seeds,)`,
    where each entry is either the single-seat score or the 2-seat mirrored mean score).
    Returns `(mean_pct, ci_lo_pct, ci_hi_pct)`.
    """
    arr = np.asarray(seed_scores, dtype=np.float64)
    n = arr.shape[0]
    if n == 0:
        return 0.0, 0.0, 0.0
    obs = 100.0 * float(np.mean(arr))
    rng = np.random.default_rng(boot_seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boots = 100.0 * arr[idx].mean(axis=1)
    lo = float(np.percentile(boots, 2.5))
    hi = float(np.percentile(boots, 97.5))
    return obs, lo, hi


def _select_stratified_eval_fork_snaps(
    eval_archive_path: Path,
    n_total: int = 200,
    seed: int = 100001,
) -> Tuple[List[Any], Dict[str, Any]]:
    """
    Selects `n_total` (200) non-swapped base snapshots stratified evenly across
    `R16-18`, `R19-21`, `R22-24`, `R25-28` (50 each) from `offside_v2026_4_r16_28_eval.btdbarch`.
    """
    snaps, hdr = load_fork_archive(eval_archive_path, expected_sim_hash=EXPECTED_SIM_HASH)
    metas = hdr["records_meta"]
    strata_defs = ((16, 18, "R16-18"), (19, 21, "R19-21"), (22, 24, "R22-24"), (25, 28, "R25-28"))

    by_s: Dict[str, List[int]] = {nm: [] for (_, _, nm) in strata_defs}
    for idx, m in enumerate(metas):
        if bool(m.get("swapped_twin", False)):
            continue
        r = int(m["round"])
        for lo, hi, nm in strata_defs:
            if lo <= r <= hi:
                by_s[nm].append(idx)
                break

    per_s = n_total // len(strata_defs)
    rng = np.random.default_rng(seed)
    chosen_indices: List[int] = []
    chosen_strata: Dict[str, int] = {}
    chosen_ep_ids: set = set()
    for (_, _, nm) in strata_defs:
        pool = by_s[nm]
        assert len(pool) >= per_s, f"Eval archive stratum {nm} has only {len(pool)} base snaps, need {per_s}"
        sel = sorted(rng.choice(pool, size=per_s, replace=False).tolist())
        chosen_indices.extend(sel)
        chosen_strata[nm] = len(sel)
        for idx in sel:
            chosen_ep_ids.add(str(metas[idx]["source_episode_id"]))

    assert len(chosen_indices) == n_total
    chosen_snaps = [snaps[i] for i in chosen_indices]
    info = {
        "eval_archive": str(eval_archive_path.relative_to(REPO_ROOT)).replace("\\", "/"),
        "archive_total_records": len(snaps),
        "selected_base_snaps": len(chosen_snaps),
        "mirrored_games_per_cell": len(chosen_snaps) * 2,
        "selected_strata": chosen_strata,
        "selected_unique_episodes": len(chosen_ep_ids),
    }
    return chosen_snaps, info


def _prepare_isolated_league(pool_dir: Path) -> List[str]:
    """Creates isolated per-run `checkpoints_phase3b/v5_pool/` seeded strictly with V5 Phase 3A models."""
    pool_dir.mkdir(parents=True, exist_ok=True)
    seeded = []
    for dst_name, src_path in (("v5_wait1.pt", PHASE3A_WAIT1), ("v5_multiwait.pt", PHASE3A_MULTIWAIT)):
        if not src_path.exists():
            raise FileNotFoundError(f"Missing Phase 3A seed checkpoint: {src_path}")
        dst = pool_dir / dst_name
        shutil.copy2(src_path, dst)
        seeded.append(dst_name)
    return seeded


def _run_phase3b_training(
    save_dir: Path,
    pool_dir: Path,
    log_file: Path,
    updates: int,
    max_wall_seconds: float,
    num_envs: int,
    rollout_steps: int,
    search_every: int,
    search_roots: int,
    search_k: int,
    search_r: int,
    search_h: int,
    search_distill_steps: int,
    seed: int,
) -> Dict[str, Any]:
    save_dir.mkdir(parents=True, exist_ok=True)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    if log_file.exists():
        log_file.unlink()
    metrics_jsonl = save_dir / "train_metrics.jsonl"
    if metrics_jsonl.exists():
        metrics_jsonl.unlink()

    # Fresh isolated pool dir so repeated runs don't inherit stale cycle snapshots
    if pool_dir.exists():
        shutil.rmtree(pool_dir)
    seeded = _prepare_isolated_league(pool_dir)

    cmd = [
        sys.executable,
        str(REPO_ROOT / "rl" / "train_v5.py"),
        "--spatial-arch", "oracle_ptr",
        "--init-ckpt", str(PHASE3A_MULTIWAIT),
        "--save-dir", str(save_dir),
        "--league-dir", str(pool_dir),
        "--log-jsonl", str(metrics_jsonl),
        "--log-file", str(log_file),
        "--run-name", "phase3b_v5_mw_search_fork25",
        "--num-envs", str(num_envs),
        "--rollout-steps", str(rollout_steps),
        "--updates", str(updates),
        "--minibatches", "8",
        "--ppo-epochs", "2",
        "--mode", "23",
        "--sim2real",
        "--disable-reserve",
        "--enable-multi-wait",
        "--rollout-cap-mult", "4.0",
        "--gamma", "1.0",
        "--gae-lambda", "0.995",
        "--shaping", "0.0",
        "--pfsp-mode", "hard",
        "--league-frac", "0.5",
        "--cycle-updates", "250",
        "--ent-coef", "0.0025",
        "--ent-coef-end", "0.0004",
        "--sub-ent-mult", "0.05",
        "--lr", "3e-4",
        "--lr-end", "5e-5",
        "--critic-lr", "5e-4",
        "--target-kl", "0.02",
        "--fork-archive", str(TRAIN_FORK_ARCHIVE),
        "--fork-prob", "0.25",
        "--fork-burnin", "8",
        "--search-every", str(search_every),
        "--search-roots", str(search_roots),
        "--search-k", str(search_k),
        "--search-r", str(search_r),
        "--search-h", str(search_h),
        "--search-distill-steps", str(search_distill_steps),
        "--log-every", "10",
        "--save-every", "50",
        "--seed", str(seed),
    ]
    if max_wall_seconds > 0.0:
        cmd.extend(["--max-wall-seconds", f"{max_wall_seconds:.1f}"])

    print(
        f"\n[PHASE 3B TRAIN] Starting v5_mw_search_fork25 "
        f"(updates={updates}, wall_cap={max_wall_seconds:.0f}s, search_every={search_every}, "
        f"search_h={search_h}, fork_prob=0.25, pool_seeded={seeded})...",
        flush=True,
    )
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), check=False)
    wall_s = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Phase 3B training failed with return code {proc.returncode}")

    return _summarize_train_metrics(save_dir, log_file, wall_s, seeded)


def _summarize_train_metrics(
    save_dir: Path,
    log_file: Path,
    measured_wall_s: float = 0.0,
    seeded_pool: Optional[List[str]] = None,
) -> Dict[str, Any]:
    metrics_jsonl = save_dir / "train_metrics.jsonl"
    rows = [json.loads(ln) for ln in metrics_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    ckpt = torch.load(save_dir / "latest.pt", map_location="cpu", weights_only=False)
    last = rows[-1] if rows else {}

    # Parse search call stats from log_file if present
    search_calls = 0
    search_q_spreads: List[float] = []
    search_times: List[float] = []
    if log_file.exists():
        for ln in log_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            if "[SEARCH U" in ln and "Q_spread=" in ln:
                search_calls += 1
                try:
                    qs = float(ln.split("Q_spread=")[1].split()[0])
                    search_q_spreads.append(qs)
                except Exception:
                    pass
                try:
                    ts = float(ln.rsplit("(", 1)[1].rstrip("s)"))
                    search_times.append(ts)
                except Exception:
                    pass

    return {
        "ckpt_path": str((save_dir / "latest.pt").relative_to(REPO_ROOT)).replace("\\", "/"),
        "updates": int(ckpt.get("update", last.get("update", 0))),
        "wall_s": round(float(ckpt.get("elapsed_s", measured_wall_s)), 2),
        "total_awake_decisions": int(ckpt.get("total_awake_decisions", last.get("total_awake_decisions", 0))),
        "total_macro_frames": int(ckpt.get("total_macro_frames", last.get("total_macro_frames", 0))),
        "total_env_game_ticks": int(ckpt.get("total_env_game_ticks", last.get("total_env_game_ticks", 0))),
        "mean_rollout_game_s": round(float(np.mean([r["rollout_game_s"] for r in rows])) if rows else 0.0, 2),
        "last_rollout_game_s": round(float(last.get("rollout_game_s", 0.0)), 2),
        "mean_dt": round(float(np.mean([r["mean_dt"] for r in rows])) if rows else 1.0, 3),
        "last_mean_dt": round(float(last.get("mean_dt", 1.0)), 3),
        "last_wait_pct": [
            round(float(last.get("wait1_pct", 0.0)), 1),
            round(float(last.get("wait4_pct", 0.0)), 1),
            round(float(last.get("wait12_pct", 0.0)), 1),
        ],
        "last_train_wr_pct": round(float(last.get("wr_pct", 0.0)), 2),
        "last_train_avg_r": round(float(last.get("avg_round", 0.0)), 2),
        "search_calls": int(search_calls),
        "search_mean_q_spread": round(float(np.mean(search_q_spreads)), 4) if search_q_spreads else 0.0,
        "search_mean_s": round(float(np.mean(search_times)), 3) if search_times else 0.0,
        "search_total_s": round(float(np.sum(search_times)), 1) if search_times else 0.0,
        "seeded_pool": seeded_pool or ["v5_wait1.pt", "v5_multiwait.pt"],
        "sim_hash": str(ckpt.get("sim_hash", "")),
    }


STAT_KEYS = ("max_farms", "max_farms_20", "max_farms_30", "upg_farm_p1", "smfc_acts", "gz_acts")


def _track_v5_step_telemetry(
    obs_priv_g: torch.Tensor,   # (B, 1030)
    at_np: np.ndarray,          # (B,) int64
    arg1_np: np.ndarray,        # (B,) int64
    active_mask: np.ndarray,    # (B,) bool
    awake_mask: np.ndarray,     # (B,) bool
    counters: Dict[str, np.ndarray],
    action_hist: np.ndarray,
) -> int:
    """
    Tracks exact live per-game V5 metrics:
      - `max_farms`: max simultaneous Farms (any tier)
      - `max_farms_20`: max simultaneous >= 2-0 Farms (round(p1 * 4) >= 2)
      - `max_farms_30`: max simultaneous >= 3-0 Farms (round(p1 * 4) >= 3)
      - `upg_farm_p1`: count of UpgradeP1 (type 6) targeting a present BananaFarm slot
      - `smfc_acts`: count of Ability (type 16) targeting a present DartMonkey slot
      - `gz_acts`: count of Ability (type 16) targeting a present MonkeyAce slot
      - `action_hist` over awake active steps (for Wait1 / Wait4 / Wait12 distribution)
    """
    B = obs_priv_g.shape[0]
    tw = obs_priv_g[:, OWN_TOWERS_START:OWN_TOWERS_END].view(B, NUM_TOWER_SLOTS, TOWER_FEAT_DIM).float()
    present = tw[..., 0] > 0.5
    is_dart = present & (tw[..., 1] > 0.5)
    is_farm = present & (tw[..., 2] > 0.5)
    is_ace = present & (tw[..., 3] > 0.5)
    p1_tier = torch.round(tw[..., 6] * 4.0)
    is_farm_20 = is_farm & (p1_tier >= 2.0)
    is_farm_30 = is_farm & (p1_tier >= 3.0)

    cur_f = is_farm.sum(dim=-1).cpu().numpy().astype(np.int32)
    cur_f20 = is_farm_20.sum(dim=-1).cpu().numpy().astype(np.int32)
    cur_f30 = is_farm_30.sum(dim=-1).cpu().numpy().astype(np.int32)
    np.maximum(counters["max_farms"], cur_f * active_mask, out=counters["max_farms"])
    np.maximum(counters["max_farms_20"], cur_f20 * active_mask, out=counters["max_farms_20"])
    np.maximum(counters["max_farms_30"], cur_f30 * active_mask, out=counters["max_farms_30"])

    act_aw = active_mask & awake_mask
    if not act_aw.any():
        return 0
    a_sub = at_np[act_aw]
    action_hist += np.bincount(a_sub, minlength=V5_NUM_TYPES)

    # Exact UpgFarmP1 (at == 6 targeting Farm slot)
    upg_p1_idx = np.flatnonzero(act_aw & (at_np == 6))
    if upg_p1_idx.size > 0:
        slots = np.clip(arg1_np[upg_p1_idx], 0, NUM_TOWER_SLOTS - 1)
        is_farm_cpu = is_farm.cpu().numpy()
        hits = is_farm_cpu[upg_p1_idx, slots]
        counters["upg_farm_p1"][upg_p1_idx[hits]] += 1

    # Exact SMFC (at == 16 targeting Dart slot) & GZ (at == 16 targeting Ace slot)
    ab_idx = np.flatnonzero(act_aw & (at_np == 16))
    if ab_idx.size > 0:
        slots = np.clip(arg1_np[ab_idx], 0, NUM_TOWER_SLOTS - 1)
        is_dart_cpu = is_dart.cpu().numpy()
        is_ace_cpu = is_ace.cpu().numpy()
        d_hits = is_dart_cpu[ab_idx, slots]
        a_hits = is_ace_cpu[ab_idx, slots]
        counters["smfc_acts"][ab_idx[d_hits]] += 1
        counters["gz_acts"][ab_idx[a_hits]] += 1

    return int(a_sub.size)


def _summarize_cell(
    wins: int,
    draws: int,
    losses: int,
    seed_scores: np.ndarray,
    term_rounds: List[int],
    max_rounds: List[int],
    game_stats: Dict[str, List[float]],
    action_hist: np.ndarray,
    total_awake_steps: int,
    boot_seed: int,
) -> Dict[str, Any]:
    n = wins + draws + losses
    score_pct, lo_pct, hi_pct = bootstrap_paired_seed_ci(seed_scores, n_resamples=BOOT_RESAMPLES, boot_seed=boot_seed)
    tr_arr = np.asarray(term_rounds, dtype=np.float64) if term_rounds else np.zeros(1, dtype=np.float64)
    mr_arr = np.asarray(max_rounds, dtype=np.float64) if max_rounds else np.zeros(1, dtype=np.float64)
    denom = max(total_awake_steps, 1)

    def _m(k: str) -> float:
        vs = game_stats[k]
        return float(np.mean(vs)) if vs else 0.0

    return {
        "n": int(n),
        "n_seeds": int(seed_scores.shape[0]),
        "wins": int(wins),
        "draws": int(draws),
        "losses": int(losses),
        "wdl": f"{wins}-{draws}-{losses}",
        "score_pct": round(score_pct, 2),
        "ci_lo_pct": round(lo_pct, 2),
        "ci_hi_pct": round(hi_pct, 2),
        "upg_farm_p1": round(_m("upg_farm_p1"), 3),
        "max_20_plus": round(_m("max_farms_20"), 3),
        "max_30_plus": round(_m("max_farms_30"), 3),
        "max_farms": round(_m("max_farms"), 3),
        "smfc_acts": round(_m("smfc_acts"), 3),
        "gz_acts": round(_m("gz_acts"), 3),
        "avg_r": round(float(np.mean(tr_arr)) if n > 0 else 0.0, 2),
        "r20_pct": round(100.0 * float(np.sum(mr_arr >= 20.0)) / max(n, 1), 2) if n > 0 else 0.0,
        "r25_pct": round(100.0 * float(np.sum(mr_arr >= 25.0)) / max(n, 1), 2) if n > 0 else 0.0,
        "wait1_pct": round(100.0 * float(action_hist[0]) / denom, 2),
        "wait4_pct": round(100.0 * float(action_hist[1]) / denom, 2),
        "wait12_pct": round(100.0 * float(action_hist[2]) / denom, 2),
        "total_awake_steps": int(total_awake_steps),
        "_seed_scores": [float(x) for x in seed_scores.tolist()],
    }


def eval_v5_vs_bot_seeded(
    model: Any,
    wait1_only: bool,
    bot_mode: int,
    seeds: List[int],
    device: torch.device,
    amp_dtype: torch.dtype,
    v5_s2r_mask: torch.Tensor,
    boot_seed: int,
    frame_skip: int = FRAME_SKIP,
    max_ticks: int = MAX_TICKS_R1,
) -> Dict[str, Any]:
    B = len(seeds)
    torch.manual_seed(seeds[0] + bot_mode * 31)
    env = btdb_env.VecOffsideEnv(
        "data", B, frame_skip, max_ticks, bot_mode, 0.0, False, ["data/maps/offside.toml"], 0, True, False, seeds[0]
    )
    env.set_disable_reserve(True)
    env.set_wait1_only(wait1_only)

    bm64 = _make_bit_masks_64(device)
    bm24 = _make_bit_masks_24(device)
    bm16 = _make_bit_masks_16(device)

    with torch.no_grad():
        cf_np, cxy_np = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
        oracle_keys = model.encode_oracle_static_keys(torch.from_numpy(cf_np).to(device, dtype=amp_dtype))
        cand_xy_g = torch.from_numpy(cxy_np).to(device, dtype=torch.float32)

    obs_np = np.empty((B, V5_OBS_DIM), dtype=np.uint16)
    tm_np = np.empty((B, V5_NUM_TYPES), dtype=np.bool_)
    pm_np = np.empty((B, V5_NUM_PTR_TYPES), dtype=np.uint32)
    cand_np = np.empty((B, 3, 2), dtype=np.uint64)
    rew_np = np.empty((B,), dtype=np.float32)
    done_np = np.empty((B,), dtype=np.float32)
    rnd_np = np.ones((B,), dtype=np.int32)
    win_np = np.empty((B,), dtype=np.int32)
    aw_np = np.ones((B,), dtype=np.uint8)
    dt_np = np.ones((B,), dtype=np.uint8)
    mids_np = np.empty((B,), dtype=np.int64)

    env.reset_v5_into_bf16(obs_np, tm_np, pm_np, place_mode="oracle_ptr", cand_bits_p0=cand_np, map_ids=mids_np)
    env.reseed_env_opponents(seeds)
    h = model.init_hidden(B, device, dtype=amp_dtype)

    finished = np.zeros(B, dtype=bool)
    counters = {k: np.zeros(B, dtype=np.int32) for k in STAT_KEYS}
    max_r_arr = np.ones(B, dtype=np.int32)
    seed_scores = np.zeros(B, dtype=np.float64)
    game_stats: Dict[str, List[float]] = {k: [] for k in STAT_KEYS}
    action_hist = np.zeros((V5_NUM_TYPES,), dtype=np.int64)
    total_awake = 0
    wins = draws = losses = 0
    term_rounds: List[int] = []
    max_rounds: List[int] = []
    max_steps = (max_ticks // frame_skip) + 64

    with torch.no_grad():
        for _ in range(max_steps):
            obs_priv = torch.from_numpy(obs_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
            obs_act = apply_v5_sim2real(obs_priv, v5_s2r_mask)
            tm_g = torch.from_numpy(tm_np).to(device, non_blocking=True)
            if wait1_only:
                tm_g[:, 1:3] = False
            pm_g = torch.from_numpy(pm_np.view(np.int32)).to(device, non_blocking=True)
            pb_g = torch.from_numpy(cand_np.view(np.int64)).to(device, non_blocking=True)
            mi_g = torch.from_numpy(mids_np).to(device, non_blocking=True)
            aw_bool = aw_np > 0
            aw_g = torch.from_numpy(aw_bool).to(device, non_blocking=True)

            out = act_v5_batch(
                model=model, env=env, player_idx=0, env_indices_np=None,
                obs_actor_gpu=obs_act, obs_priv_gpu=None, tmask_gpu=tm_g, pmask_gpu=pm_g,
                place_bits_gpu=pb_g, map_ids_gpu=mi_g, awake_mask_gpu=aw_g, awake_mask_cpu=aw_bool,
                h=h, hc=None, bit_masks_64=bm64, bit_masks_24=bm24, bit_masks_16=bm16,
                oracle_static_keys=oracle_keys, oracle_cand_xy=cand_xy_g,
                greedy=False, compute_logp=False, amp_dtype=amp_dtype,
            )
            h = out["h"]
            total_awake += _track_v5_step_telemetry(
                obs_priv, out["at_np"], out["arg1_np"], ~finished, aw_bool, counters, action_hist
            )
            env.step_v5_into_bf16(
                out["at_np"], out["arg1_np"], out["arg2_np"],
                None, None, None,
                obs_np, tm_np, pm_np, rew_np, done_np, rnd_np, win_np, aw_np, dt_np,
                place_mode="oracle_ptr", cand_bits_p0=cand_np, map_ids=mids_np,
            )
            act_np = ~finished
            max_r_arr[act_np] = np.maximum(max_r_arr[act_np], rnd_np[act_np])
            d_mask = done_np > 0.5
            if d_mask.any():
                just = d_mask & (~finished)
                for i in np.flatnonzero(just):
                    finished[i] = True
                    tr = int(rnd_np[i])
                    mr = max(int(max_r_arr[i]), tr)
                    term_rounds.append(tr)
                    max_rounds.append(mr)
                    wc = int(win_np[i])
                    if wc > 0:
                        wins += 1
                        seed_scores[i] = 1.0
                    elif wc < 0:
                        losses += 1
                        seed_scores[i] = 0.0
                    else:
                        draws += 1
                        seed_scores[i] = 0.5
                    for k in STAT_KEYS:
                        game_stats[k].append(float(counters[k][i]))
                h[:, torch.from_numpy(d_mask).to(device), :] = 0.0
            if finished.all():
                break

    assert finished.all(), f"Not all bot games finished within {max_steps} steps"
    return _summarize_cell(
        wins, draws, losses, seed_scores, term_rounds, max_rounds, game_stats, action_hist, total_awake, boot_seed
    )


def eval_v5_vs_v5_mirrored(
    model_a: Any,
    wait1_a: bool,
    model_b: Any,
    wait1_b: bool,
    seeds: List[int],
    device: torch.device,
    amp_dtype: torch.dtype,
    v5_s2r_mask: torch.Tensor,
    boot_seed: int,
    frame_skip: int = FRAME_SKIP,
    max_ticks: int = MAX_TICKS_R1,
    fork_snaps: Optional[List[Any]] = None,
) -> Dict[str, Any]:
    """Mirrored 2xlen(seeds) V5 vs V5 eval (R1-start or held-out Fork) with paired-by-seed bootstrap CIs."""
    B = len(seeds)
    bm64 = _make_bit_masks_64(device)
    bm24 = _make_bit_masks_24(device)
    bm16 = _make_bit_masks_16(device)
    v4_sw, tail_sw = _make_v5_swap_cols(device)

    a_wins = a_draws = a_losses = 0
    term_rounds_all: List[int] = []
    max_rounds_all: List[int] = []
    stats_a: Dict[str, List[float]] = {k: [] for k in STAT_KEYS}
    hist_a = np.zeros((V5_NUM_TYPES,), dtype=np.int64)
    aw_tot_a = 0
    seat_scores_pct: List[float] = []
    per_seed_seat = np.zeros((2, B), dtype=np.float64)

    for half_idx, a_is_p0 in enumerate((True, False)):
        torch.manual_seed(seeds[0] + 10007 * (half_idx + 1))
        env = btdb_env.VecOffsideEnv(
            "data", B, frame_skip, max_ticks, 0, 0.0, False, ["data/maps/offside.toml"], 0, True, False, seeds[0]
        )
        env.set_disable_reserve(True)
        env.set_wait1_only(wait1_a and wait1_b)

        with torch.no_grad():
            cf_np, cxy_np = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
            cf_g = torch.from_numpy(cf_np).to(device, dtype=amp_dtype)
            cxy_g = torch.from_numpy(cxy_np).to(device, dtype=torch.float32)
            m0, w1_0 = (model_a, wait1_a) if a_is_p0 else (model_b, wait1_b)
            m1, w1_1 = (model_b, wait1_b) if a_is_p0 else (model_a, wait1_a)
            ok0 = m0.encode_oracle_static_keys(cf_g)
            ok1 = m1.encode_oracle_static_keys(cf_g)

        obs0_np = np.empty((B, V5_OBS_DIM), dtype=np.uint16)
        tm0_np = np.empty((B, V5_NUM_TYPES), dtype=np.bool_)
        pm0_np = np.empty((B, V5_NUM_PTR_TYPES), dtype=np.uint32)
        cand0_np = np.empty((B, 3, 2), dtype=np.uint64)
        obs1_np = np.empty((B, V5_P1_COMPACT_DIM), dtype=np.uint16)
        tm1_np = np.empty((B, V5_NUM_TYPES), dtype=np.bool_)
        pm1_np = np.empty((B, V5_NUM_PTR_TYPES), dtype=np.uint32)
        cand1_np = np.empty((B, 3, 2), dtype=np.uint64)
        rew_np = np.empty((B,), dtype=np.float32)
        done_np = np.empty((B,), dtype=np.float32)
        rnd_np = np.ones((B,), dtype=np.int32)
        win_np = np.empty((B,), dtype=np.int32)
        aw0_np = np.ones((B,), dtype=np.uint8)
        dt0_np = np.ones((B,), dtype=np.uint8)
        aw1_np = np.ones((B,), dtype=np.uint8)
        dt1_np = np.ones((B,), dtype=np.uint8)
        mids_np = np.empty((B,), dtype=np.int64)

        if fork_snaps is not None:
            assert len(fork_snaps) == B
            env.restore_groups_from_snapshots(fork_snaps, 1)
            env.extract_obs_v5_into_bf16(
                obs0_np, tm0_np, pm0_np, place_mode="oracle_ptr", cand_bits_p0=cand0_np,
                obs_p1=obs1_np, type_mask_p1=tm1_np, ptr_mask_p1=pm1_np, cand_bits_p1=cand1_np, map_ids=mids_np,
            )
            max_r_arr = np.array([int(s.round) for s in fork_snaps], dtype=np.int32)
        else:
            env.reset_v5_into_bf16(
                obs0_np, tm0_np, pm0_np, place_mode="oracle_ptr", cand_bits_p0=cand0_np,
                obs_p1=obs1_np, type_mask_p1=tm1_np, ptr_mask_p1=pm1_np, cand_bits_p1=cand1_np, map_ids=mids_np,
            )
            env.reseed_env_opponents(seeds)
            max_r_arr = np.ones((B,), dtype=np.int32)

        h0 = m0.init_hidden(B, device, dtype=amp_dtype)
        h1 = m1.init_hidden(B, device, dtype=amp_dtype)

        finished = np.zeros(B, dtype=bool)
        c0 = {k: np.zeros(B, dtype=np.int32) for k in STAT_KEYS}
        c1 = {k: np.zeros(B, dtype=np.int32) for k in STAT_KEYS}
        hw = hd = hl = 0
        max_steps = (max_ticks // frame_skip) + 64

        with torch.no_grad():
            for _ in range(max_steps):
                o0_priv = torch.from_numpy(obs0_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
                o1_comp = torch.from_numpy(obs1_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
                o1_priv = reconstruct_v5_p1_from_compact(o0_priv, o1_comp, v4_sw, tail_sw)
                mi_g = torch.from_numpy(mids_np).to(device, non_blocking=True)

                tm0_g = torch.from_numpy(tm0_np).to(device, non_blocking=True)
                if w1_0:
                    tm0_g[:, 1:3] = False
                pm0_g = torch.from_numpy(pm0_np.view(np.int32)).to(device, non_blocking=True)
                pb0_g = torch.from_numpy(cand0_np.view(np.int64)).to(device, non_blocking=True)
                aw0_b = aw0_np > 0
                aw0_g = torch.from_numpy(aw0_b).to(device, non_blocking=True)

                tm1_g = torch.from_numpy(tm1_np).to(device, non_blocking=True)
                if w1_1:
                    tm1_g[:, 1:3] = False
                pm1_g = torch.from_numpy(pm1_np.view(np.int32)).to(device, non_blocking=True)
                pb1_g = torch.from_numpy(cand1_np.view(np.int64)).to(device, non_blocking=True)
                aw1_b = aw1_np > 0
                aw1_g = torch.from_numpy(aw1_b).to(device, non_blocking=True)

                out0 = act_v5_batch(
                    model=m0, env=env, player_idx=0, env_indices_np=None,
                    obs_actor_gpu=apply_v5_sim2real(o0_priv, v5_s2r_mask), obs_priv_gpu=None,
                    tmask_gpu=tm0_g, pmask_gpu=pm0_g, place_bits_gpu=pb0_g, map_ids_gpu=mi_g,
                    awake_mask_gpu=aw0_g, awake_mask_cpu=aw0_b, h=h0, hc=None,
                    bit_masks_64=bm64, bit_masks_24=bm24, bit_masks_16=bm16,
                    oracle_static_keys=ok0, oracle_cand_xy=cxy_g,
                    greedy=False, compute_logp=False, amp_dtype=amp_dtype,
                )
                out1 = act_v5_batch(
                    model=m1, env=env, player_idx=1, env_indices_np=None,
                    obs_actor_gpu=apply_v5_sim2real(o1_priv, v5_s2r_mask), obs_priv_gpu=None,
                    tmask_gpu=tm1_g, pmask_gpu=pm1_g, place_bits_gpu=pb1_g, map_ids_gpu=mi_g,
                    awake_mask_gpu=aw1_g, awake_mask_cpu=aw1_b, h=h1, hc=None,
                    bit_masks_64=bm64, bit_masks_24=bm24, bit_masks_16=bm16,
                    oracle_static_keys=ok1, oracle_cand_xy=cxy_g,
                    greedy=False, compute_logp=False, amp_dtype=amp_dtype,
                )
                h0, h1 = out0["h"], out1["h"]

                if a_is_p0:
                    aw_tot_a += _track_v5_step_telemetry(o0_priv, out0["at_np"], out0["arg1_np"], ~finished, aw0_b, c0, hist_a)
                else:
                    aw_tot_a += _track_v5_step_telemetry(o1_priv, out1["at_np"], out1["arg1_np"], ~finished, aw1_b, c1, hist_a)

                env.step_v5_into_bf16(
                    out0["at_np"], out0["arg1_np"], out0["arg2_np"],
                    out1["at_np"], out1["arg1_np"], out1["arg2_np"],
                    obs0_np, tm0_np, pm0_np, rew_np, done_np, rnd_np, win_np, aw0_np, dt0_np,
                    place_mode="oracle_ptr", cand_bits_p0=cand0_np,
                    obs_p1=obs1_np, type_mask_p1=tm1_np, ptr_mask_p1=pm1_np, cand_bits_p1=cand1_np,
                    awake_p1=aw1_np, dt_p1=dt1_np, map_ids=mids_np,
                )
                act_np = ~finished
                max_r_arr[act_np] = np.maximum(max_r_arr[act_np], rnd_np[act_np])
                d_mask = done_np > 0.5
                if d_mask.any():
                    just = d_mask & (~finished)
                    for i in np.flatnonzero(just):
                        finished[i] = True
                        tr = int(rnd_np[i])
                        mr = max(int(max_r_arr[i]), tr)
                        term_rounds_all.append(tr)
                        max_rounds_all.append(mr)
                        wc = int(win_np[i])
                        awc = wc if a_is_p0 else -wc
                        if awc > 0:
                            a_wins += 1; hw += 1; per_seed_seat[half_idx, i] = 1.0
                        elif awc < 0:
                            a_losses += 1; hl += 1; per_seed_seat[half_idx, i] = 0.0
                        else:
                            a_draws += 1; hd += 1; per_seed_seat[half_idx, i] = 0.5
                        ca = c0 if a_is_p0 else c1
                        for k in STAT_KEYS:
                            stats_a[k].append(float(ca[k][i]))
                    dg = torch.from_numpy(d_mask).to(device)
                    h0[:, dg, :] = 0.0
                    h1[:, dg, :] = 0.0
                if finished.all():
                    break
        assert finished.all(), f"Not all V5-vs-V5 games finished within {max_steps} steps"
        seat_scores_pct.append(round(100.0 * (hw + 0.5 * hd) / max(hw + hd + hl, 1), 2))

    paired_scores = 0.5 * (per_seed_seat[0] + per_seed_seat[1])
    res = _summarize_cell(
        a_wins, a_draws, a_losses, paired_scores, term_rounds_all, max_rounds_all,
        stats_a, hist_a, aw_tot_a, boot_seed,
    )
    res["as_p0_pct"] = seat_scores_pct[0]
    res["as_p1_pct"] = seat_scores_pct[1]
    return res


def eval_v5_vs_v4_mirrored(
    v5_model: Any,
    wait1_only: bool,
    v4_model: Any,
    seeds: List[int],
    device: torch.device,
    amp_dtype: torch.dtype,
    v5_s2r_mask: torch.Tensor,
    v4_s2r_mask: torch.Tensor,
    boot_seed: int,
    frame_skip: int = FRAME_SKIP,
    max_ticks: int = MAX_TICKS_R1,
    fork_snaps: Optional[List[Any]] = None,
) -> Dict[str, Any]:
    """Mirrored 2xlen(seeds) V5 vs V4 eval via `step_mixed_v4_v5_into_bf16` (R1-start or held-out Fork)."""
    B = len(seeds)
    bm64 = _make_bit_masks_64(device)
    bm24 = _make_bit_masks_24(device)
    bm16 = _make_bit_masks_16(device)

    v5_wins = draws = v4_wins = 0
    term_rounds_all: List[int] = []
    max_rounds_all: List[int] = []
    game_stats: Dict[str, List[float]] = {k: [] for k in STAT_KEYS}
    action_hist = np.zeros((V5_NUM_TYPES,), dtype=np.int64)
    total_awake = 0
    seat_scores_pct: List[float] = []
    per_seed_seat = np.zeros((2, B), dtype=np.float64)

    for half_idx, v5_is_p0 in enumerate((True, False)):
        torch.manual_seed(seeds[0] + 20011 * (half_idx + 1))
        env = btdb_env.VecOffsideEnv(
            "data", B, frame_skip, max_ticks, 0, 0.0, False, ["data/maps/offside.toml"], 0, True, False, seeds[0]
        )
        env.set_disable_reserve(True)
        env.set_wait1_only(wait1_only)

        with torch.no_grad():
            sp_tab = torch.from_numpy(env.map_spatial_table()).to(device, dtype=amp_dtype)
            v4_k_tab = v4_model.encode_coarse_table(sp_tab)
            cf_np, cxy_np = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
            oracle_keys = v5_model.encode_oracle_static_keys(torch.from_numpy(cf_np).to(device, dtype=amp_dtype))
            cand_xy_g = torch.from_numpy(cxy_np).to(device, dtype=torch.float32)

        obs0_np = np.empty((B, V5_OBS_DIM), dtype=np.uint16)
        tm0_np = np.empty((B, V5_NUM_TYPES), dtype=np.bool_)
        pm0_np = np.empty((B, V5_NUM_PTR_TYPES), dtype=np.uint32)
        obs1_np = np.empty((B, V5_OBS_DIM), dtype=np.uint16)
        tm1_np = np.empty((B, V5_NUM_TYPES), dtype=np.bool_)
        pm1_np = np.empty((B, V5_NUM_PTR_TYPES), dtype=np.uint32)
        cand0_np = np.empty((B, 3, 2), dtype=np.uint64)
        cand1_np = np.empty((B, 3, 2), dtype=np.uint64)
        v4_tm_np = np.empty((B, SPATIAL_NUM_TYPES), dtype=np.bool_)
        rew_np = np.empty((B,), dtype=np.float32)
        done_np = np.empty((B,), dtype=np.float32)
        rnd_np = np.ones((B,), dtype=np.int32)
        win_np = np.empty((B,), dtype=np.int32)
        aw0_np = np.ones((B,), dtype=np.uint8)
        aw1_np = np.ones((B,), dtype=np.uint8)
        mids_np = np.empty((B,), dtype=np.int64)

        if fork_snaps is not None:
            assert len(fork_snaps) == B
            env.restore_groups_from_snapshots(fork_snaps, 1)
            env.extract_obs_v5_into_bf16(
                obs0_np, tm0_np, pm0_np, place_mode="oracle_ptr", cand_bits_p0=cand0_np,
                obs_p1=obs1_np, type_mask_p1=tm1_np, ptr_mask_p1=pm1_np, cand_bits_p1=cand1_np, map_ids=mids_np,
            )
            max_r_arr = np.array([int(s.round) for s in fork_snaps], dtype=np.int32)
        else:
            env.reset_v5_into_bf16(
                obs0_np, tm0_np, pm0_np, place_mode="oracle_ptr", cand_bits_p0=cand0_np,
                obs_p1=obs1_np, type_mask_p1=tm1_np, ptr_mask_p1=pm1_np, cand_bits_p1=cand1_np, map_ids=mids_np,
            )
            env.reseed_env_opponents(seeds)
            max_r_arr = np.ones((B,), dtype=np.int32)

        h_v5 = v5_model.init_hidden(B, device, dtype=amp_dtype)
        h_v4 = v4_model.init_hidden(B, device, dtype=amp_dtype)

        finished = np.zeros(B, dtype=bool)
        counters = {k: np.zeros(B, dtype=np.int32) for k in STAT_KEYS}
        hw = hd = hl = 0
        v5_pi = 0 if v5_is_p0 else 1
        v4_pi = 1 if v5_is_p0 else 0
        max_steps = (max_ticks // frame_skip) + 64

        with torch.no_grad():
            for _ in range(max_steps):
                o0_priv = torch.from_numpy(obs0_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
                o1_priv = torch.from_numpy(obs1_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
                mi_g = torch.from_numpy(mids_np).to(device, non_blocking=True)

                o_v5_priv = o0_priv if v5_is_p0 else o1_priv
                o_v4_priv = o1_priv if v5_is_p0 else o0_priv

                tm_v5_g = torch.from_numpy(tm0_np if v5_is_p0 else tm1_np).to(device, non_blocking=True)
                if wait1_only:
                    tm_v5_g[:, 1:3] = False
                pm_v5_g = torch.from_numpy((pm0_np if v5_is_p0 else pm1_np).view(np.int32)).to(device, non_blocking=True)
                pb_v5_g = torch.from_numpy((cand0_np if v5_is_p0 else cand1_np).view(np.int64)).to(device, non_blocking=True)
                aw_v5_b = (aw0_np if v5_is_p0 else aw1_np) > 0
                aw_v5_g = torch.from_numpy(aw_v5_b).to(device, non_blocking=True)

                out_v5 = act_v5_batch(
                    model=v5_model, env=env, player_idx=v5_pi, env_indices_np=None,
                    obs_actor_gpu=apply_v5_sim2real(o_v5_priv, v5_s2r_mask), obs_priv_gpu=None,
                    tmask_gpu=tm_v5_g, pmask_gpu=pm_v5_g, place_bits_gpu=pb_v5_g, map_ids_gpu=mi_g,
                    awake_mask_gpu=aw_v5_g, awake_mask_cpu=aw_v5_b, h=h_v5, hc=None,
                    bit_masks_64=bm64, bit_masks_24=bm24, bit_masks_16=bm16,
                    oracle_static_keys=oracle_keys, oracle_cand_xy=cand_xy_g,
                    greedy=False, compute_logp=False, amp_dtype=amp_dtype,
                )
                h_v5 = out_v5["h"]
                total_awake += _track_v5_step_telemetry(
                    o_v5_priv, out_v5["at_np"], out_v5["arg1_np"], ~finished, aw_v5_b, counters, action_hist
                )

                o_v4_act = apply_v4_sim2real(v5_obs_to_v4_obs(o_v4_priv), v4_s2r_mask)
                env.get_spatial_type_masks_into(v4_pi, v4_tm_np)
                v4_tm_g = torch.from_numpy(v4_tm_np).to(device, non_blocking=True)
                at4, ac4, af4, _, _, _, _, _, h_v4, _, _ = act_spatial_batch(
                    v4_model, env, v4_pi, None, o_v4_act, v4_tm_g, None, mi_g,
                    v4_k_tab, h_v4, bm64, greedy=False, amp_dtype=amp_dtype,
                )

                if v5_is_p0:
                    at0, a10, a20 = out_v5["at_np"], out_v5["arg1_np"], out_v5["arg2_np"]
                    at1, a11, a21 = at4, ac4, af4
                else:
                    at0, a10, a20 = at4, ac4, af4
                    at1, a11, a21 = out_v5["at_np"], out_v5["arg1_np"], out_v5["arg2_np"]

                env.step_mixed_v4_v5_into_bf16(
                    v5_is_p0, (not v5_is_p0),
                    at0, a10, a20, at1, a11, a21,
                    obs0_np, tm0_np, pm0_np, obs1_np, tm1_np, pm1_np,
                    rew_np, done_np, rnd_np, win_np, aw0_np, aw1_np,
                    place_mode="oracle_ptr", cand_bits_p0=cand0_np, cand_bits_p1=cand1_np, map_ids=mids_np,
                )
                act_np = ~finished
                max_r_arr[act_np] = np.maximum(max_r_arr[act_np], rnd_np[act_np])
                d_mask = done_np > 0.5
                if d_mask.any():
                    just = d_mask & (~finished)
                    for i in np.flatnonzero(just):
                        finished[i] = True
                        tr = int(rnd_np[i])
                        mr = max(int(max_r_arr[i]), tr)
                        term_rounds_all.append(tr)
                        max_rounds_all.append(mr)
                        wc = int(win_np[i])
                        v5_wc = wc if v5_is_p0 else -wc
                        if v5_wc > 0:
                            v5_wins += 1; hw += 1; per_seed_seat[half_idx, i] = 1.0
                        elif v5_wc < 0:
                            v4_wins += 1; hl += 1; per_seed_seat[half_idx, i] = 0.0
                        else:
                            draws += 1; hd += 1; per_seed_seat[half_idx, i] = 0.5
                        for k in STAT_KEYS:
                            game_stats[k].append(float(counters[k][i]))
                    dg = torch.from_numpy(d_mask).to(device)
                    h_v5[:, dg, :] = 0.0
                    h_v4[:, dg, :] = 0.0
                if finished.all():
                    break
        assert finished.all(), f"Not all V5-vs-V4 games finished within {max_steps} steps"
        seat_scores_pct.append(round(100.0 * (hw + 0.5 * hd) / max(hw + hd + hl, 1), 2))

    paired_scores = 0.5 * (per_seed_seat[0] + per_seed_seat[1])
    res = _summarize_cell(
        v5_wins, draws, v4_wins, paired_scores, term_rounds_all, max_rounds_all,
        game_stats, action_hist, total_awake, boot_seed,
    )
    res["as_p0_pct"] = seat_scores_pct[0]
    res["as_p1_pct"] = seat_scores_pct[1]
    return res


def _pool_cells_paired(cells: List[Dict[str, Any]], boot_seed: int) -> Dict[str, Any]:
    """Pools multiple cells with paired-by-seed bootstrap across the matched 200 seeds."""
    w = sum(c["wins"] for c in cells)
    d = sum(c["draws"] for c in cells)
    l = sum(c["losses"] for c in cells)
    n = w + d + l
    mat = np.stack([np.asarray(c["_seed_scores"], dtype=np.float64) for c in cells], axis=0)  # (M, N_seeds)
    per_seed_mean = mat.mean(axis=0)
    sc, lo, hi = bootstrap_paired_seed_ci(per_seed_mean, n_resamples=BOOT_RESAMPLES, boot_seed=boot_seed)
    tot_aw = max(sum(c["total_awake_steps"] for c in cells), 1)
    w1 = sum(c["wait1_pct"] * c["total_awake_steps"] for c in cells) / tot_aw
    w4 = sum(c["wait4_pct"] * c["total_awake_steps"] for c in cells) / tot_aw
    w12 = sum(c["wait12_pct"] * c["total_awake_steps"] for c in cells) / tot_aw
    return {
        "n": int(n),
        "n_seeds": int(per_seed_mean.shape[0]),
        "wins": int(w),
        "draws": int(d),
        "losses": int(l),
        "wdl": f"{w}-{d}-{l}",
        "score_pct": round(sc, 2),
        "ci_lo_pct": round(lo, 2),
        "ci_hi_pct": round(hi, 2),
        "upg_farm_p1": round(float(np.mean([c["upg_farm_p1"] for c in cells])), 3),
        "max_20_plus": round(float(np.mean([c["max_20_plus"] for c in cells])), 3),
        "max_30_plus": round(float(np.mean([c["max_30_plus"] for c in cells])), 3),
        "smfc_acts": round(float(np.mean([c["smfc_acts"] for c in cells])), 3),
        "gz_acts": round(float(np.mean([c["gz_acts"] for c in cells])), 3),
        "avg_r": round(float(np.mean([c["avg_r"] for c in cells])), 2),
        "r20_pct": round(float(np.mean([c["r20_pct"] for c in cells])), 2),
        "r25_pct": round(float(np.mean([c["r25_pct"] for c in cells])), 2),
        "wait1_pct": round(w1, 2),
        "wait4_pct": round(w4, 2),
        "wait12_pct": round(w12, 2),
    }


def _strip_internal(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_internal(v) for k, v in obj.items() if not k.startswith("_")}
    if isinstance(obj, list):
        return [_strip_internal(v) for v in obj]
    return obj


def _fmt_cell_row(label: str, c: Dict[str, Any]) -> str:
    return (
        f"| {label} | {c['wdl']} | **{c['score_pct']:5.2f}%** [{c['ci_lo_pct']:4.1f}%, {c['ci_hi_pct']:4.1f}%] | "
        f"{c['upg_farm_p1']:.2f} | {c['max_20_plus']:.2f} | {c['max_30_plus']:.2f} | "
        f"{c['smfc_acts']:.2f} | {c['gz_acts']:.2f} | "
        f"{c['avg_r']:.2f} | {c['r20_pct']:4.1f}% | {c['r25_pct']:4.1f}% | "
        f"{c['wait1_pct']:.1f}/{c['wait4_pct']:.1f}/{c['wait12_pct']:.1f}% |"
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Phase 3B: V5 Multi-Wait + Gumbel CRN Search + 25% v2026.4 Forks")
    p.add_argument("--updates", type=int, default=1000)
    p.add_argument("--max-wall-seconds", type=float, default=2400.0)
    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--rollout-steps", type=int, default=128)
    p.add_argument("--search-every", type=int, default=0)
    p.add_argument("--search-roots", type=int, default=16)
    p.add_argument("--search-k", type=int, default=8)
    p.add_argument("--search-r", type=int, default=2)
    p.add_argument("--search-h", type=int, default=64)
    p.add_argument("--search-distill-steps", type=int, default=2)
    p.add_argument("--seed", type=int, default=7401)
    p.add_argument("--skip-train", action="store_true")
    p.add_argument("--out-dir", default="logs/phase3b_v5_search")
    args = p.parse_args(argv)

    sim_hash = str(btdb_env.sim_hash("data", ["data/maps/offside.toml"]))
    assert sim_hash in ACCEPTED_SIM_HASHES, f"Unexpected sim_hash: {sim_hash} not in {sorted(ACCEPTED_SIM_HASHES)}"
    assert str(btdb_env.SIM_PHYSICS_VERSION) in ACCEPTED_PHYSICS_VERSIONS, (
        f"Unexpected physics version: {btdb_env.SIM_PHYSICS_VERSION}"
    )

    ckpt_dir = REPO_ROOT / "checkpoints_phase3b" / "v5_mw_search_fork25"
    pool_dir = REPO_ROOT / "checkpoints_phase3b" / "v5_pool"
    out_dir = REPO_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    train_log = out_dir / "train_v5_3b.log"

    # Stage 2: Main Training
    if args.skip_train:
        train_meta = _summarize_train_metrics(ckpt_dir, train_log)
    else:
        train_meta = _run_phase3b_training(
            save_dir=ckpt_dir,
            pool_dir=pool_dir,
            log_file=train_log,
            updates=args.updates,
            max_wall_seconds=args.max_wall_seconds,
            num_envs=args.num_envs,
            rollout_steps=args.rollout_steps,
            search_every=args.search_every,
            search_roots=args.search_roots,
            search_k=args.search_k,
            search_r=args.search_r,
            search_h=args.search_h,
            search_distill_steps=args.search_distill_steps,
            seed=args.seed,
        )

    # Stage 3: Comprehensive Evaluation (200 fresh unused matched seeds 100001..100200)
    print(
        "\n[PHASE 3B EVAL] Loading models for 200-seed evaluation (100001..100200, native T=1.0, sim2real=True)...",
        flush=True,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    v5_s2r = build_v5_sim2real_mask(V5_OBS_DIM, device, amp_dtype)
    v4_s2r = build_v4_sim2real_mask(V4_OBS_DIM, device, amp_dtype)

    m_3b, _ = load_v5_model(str(ckpt_dir / "latest.pt"), device, expected_sim_hash=sim_hash)
    m_3b = m_3b.to(device=device, dtype=amp_dtype).eval()
    m_mw, _ = load_v5_model(str(PHASE3A_MULTIWAIT), device, expected_sim_hash=sim_hash)
    m_mw = m_mw.to(device=device, dtype=amp_dtype).eval()
    m_w1, _ = load_v5_model(str(PHASE3A_WAIT1), device, expected_sim_hash=sim_hash)
    m_w1 = m_w1.to(device=device, dtype=amp_dtype).eval()
    if device.type == "cuda":
        m_3b.gru.flatten_parameters()
        m_mw.gru.flatten_parameters()
        m_w1.gru.flatten_parameters()

    t_eval0 = time.perf_counter()
    bseed = 20263100

    # 1. 10-Bot Gauntlet (200 games/bot = 2,000 games)
    print("\n[EVAL 1/4] 10-Bot Gauntlet (200 fresh seeds/bot = 2,000 games)...", flush=True)
    bot_results: Dict[str, Dict[str, Any]] = {}
    for bot_name in DEFAULT_BOT_POOL:
        _, bot_mode = BOT_MODE_REGISTRY[bot_name.lower()]
        bseed += 1
        res = eval_v5_vs_bot_seeded(m_3b, False, bot_mode, EVAL_SEEDS, device, amp_dtype, v5_s2r, boot_seed=bseed)
        bot_results[bot_name] = res
        print(
            f"  -> 3B vs {bot_name:12s}: {res['wdl']:10s} ({res['score_pct']:5.2f}% "
            f"[{res['ci_lo_pct']:4.1f}%, {res['ci_hi_pct']:4.1f}%]) | "
            f"UpgFP1={res['upg_farm_p1']:.2f} 20+={res['max_20_plus']:.2f} 30+={res['max_30_plus']:.2f} "
            f"SMFC={res['smfc_acts']:.2f} GZ={res['gz_acts']:.2f} AvgR={res['avg_r']:.2f} "
            f"R20+={res['r20_pct']:.1f}% R25+={res['r25_pct']:.1f}% "
            f"W={res['wait1_pct']:.0f}/{res['wait4_pct']:.0f}/{res['wait12_pct']:.0f}%",
            flush=True,
        )
    bseed += 1
    pooled_bots = _pool_cells_paired(list(bot_results.values()), boot_seed=bseed)
    print(
        f"  => Pooled 10-Bot (2000g): {pooled_bots['wdl']} ({pooled_bots['score_pct']:.2f}% "
        f"[{pooled_bots['ci_lo_pct']:.1f}%, {pooled_bots['ci_hi_pct']:.1f}%])",
        flush=True,
    )

    # 2. V5 Progression H2H (400 mirrored games each)
    print("\n[EVAL 2/4] V5 Progression H2H (200 seeds x 2 seats = 400 mirrored games/cell)...", flush=True)
    v5_h2h_results: Dict[str, Dict[str, Any]] = {}
    for opp_name, opp_m, opp_w1 in (("v5_multiwait", m_mw, False), ("v5_wait1", m_w1, True)):
        bseed += 1
        res = eval_v5_vs_v5_mirrored(m_3b, False, opp_m, opp_w1, EVAL_SEEDS, device, amp_dtype, v5_s2r, boot_seed=bseed)
        v5_h2h_results[opp_name] = res
        print(
            f"  -> 3B vs {opp_name:14s}: {res['wdl']:10s} ({res['score_pct']:5.2f}% "
            f"[{res['ci_lo_pct']:4.1f}%, {res['ci_hi_pct']:4.1f}%] | P0={res['as_p0_pct']:.1f}% P1={res['as_p1_pct']:.1f}%) | "
            f"UpgFP1={res['upg_farm_p1']:.2f} 20+={res['max_20_plus']:.2f} 30+={res['max_30_plus']:.2f} "
            f"SMFC={res['smfc_acts']:.2f} GZ={res['gz_acts']:.2f} AvgR={res['avg_r']:.2f} "
            f"R20+={res['r20_pct']:.1f}% R25+={res['r25_pct']:.1f}% "
            f"W={res['wait1_pct']:.0f}/{res['wait4_pct']:.0f}/{res['wait12_pct']:.0f}%",
            flush=True,
        )

    # 3. Cross-Architecture H2H vs Mature V4 Champions (400 mirrored games each)
    print("\n[EVAL 3/4] Cross-Arch H2H vs V4 Champions (200 seeds x 2 seats = 400 mirrored games/cell)...", flush=True)
    v4_results: Dict[str, Dict[str, Any]] = {}
    v4_models_cache: Dict[str, Any] = {}
    for v4_name, v4_rel, v4_allow_legacy in V4_BENCHMARKS:
        v4_m, v4_ck = load_spatial_model(
            str(REPO_ROOT / v4_rel),
            device,
            expected_sim_hash=sim_hash,
            allow_hash_mismatch=bool(v4_allow_legacy),
        )
        if not bool(v4_ck.get("sim2real", False)):
            raise ValueError(f"V4 benchmark {v4_name} ({v4_rel}) must have sim2real=True")
        v4_m = v4_m.to(device=device, dtype=amp_dtype).eval()
        if device.type == "cuda":
            v4_m.gru.flatten_parameters()
        v4_models_cache[v4_name] = v4_m
        bseed += 1
        res = eval_v5_vs_v4_mirrored(
            m_3b, False, v4_m, EVAL_SEEDS, device, amp_dtype, v5_s2r, v4_s2r, boot_seed=bseed
        )
        v4_results[v4_name] = res
        print(
            f"  -> 3B vs {v4_name:16s}: {res['wdl']:10s} ({res['score_pct']:5.2f}% "
            f"[{res['ci_lo_pct']:4.1f}%, {res['ci_hi_pct']:4.1f}%] | P0={res['as_p0_pct']:.1f}% P1={res['as_p1_pct']:.1f}%) | "
            f"UpgFP1={res['upg_farm_p1']:.2f} 20+={res['max_20_plus']:.2f} 30+={res['max_30_plus']:.2f} "
            f"SMFC={res['smfc_acts']:.2f} GZ={res['gz_acts']:.2f} AvgR={res['avg_r']:.2f} "
            f"R20+={res['r20_pct']:.1f}% R25+={res['r25_pct']:.1f}% "
            f"W={res['wait1_pct']:.0f}/{res['wait4_pct']:.0f}/{res['wait12_pct']:.0f}%",
            flush=True,
        )
    bseed += 1
    pooled_v4 = _pool_cells_paired(list(v4_results.values()), boot_seed=bseed)
    print(
        f"  => Pooled vs V4 (1600g): {pooled_v4['wdl']} ({pooled_v4['score_pct']:.2f}% "
        f"[{pooled_v4['ci_lo_pct']:.1f}%, {pooled_v4['ci_hi_pct']:.1f}%])",
        flush=True,
    )

    # 4. Held-Out Episode-Split R16-R28 Fork Eval (400 mirrored games each)
    print("\n[EVAL 4/4] Held-Out Episode-Split R16-R28 Fork Eval (200 stratified base snaps x 2 seats = 400 games/cell)...", flush=True)
    fork_snaps, fork_info = _select_stratified_eval_fork_snaps(EVAL_FORK_ARCHIVE, n_total=len(EVAL_SEEDS), seed=EVAL_SEEDS[0])
    print(
        f"  Loaded {fork_info['selected_base_snaps']} stratified eval base snaps "
        f"(strata={fork_info['selected_strata']}, unique_episodes={fork_info['selected_unique_episodes']})",
        flush=True,
    )
    fork_results: Dict[str, Dict[str, Any]] = {}

    bseed += 1
    res_fk_mw = eval_v5_vs_v5_mirrored(
        m_3b, False, m_mw, False, EVAL_SEEDS, device, amp_dtype, v5_s2r,
        boot_seed=bseed, max_ticks=MAX_TICKS_FORK, fork_snaps=fork_snaps,
    )
    fork_results["v5_multiwait"] = res_fk_mw
    print(
        f"  -> 3B vs v5_multiwait (FORK): {res_fk_mw['wdl']:10s} ({res_fk_mw['score_pct']:5.2f}% "
        f"[{res_fk_mw['ci_lo_pct']:4.1f}%, {res_fk_mw['ci_hi_pct']:4.1f}%] | P0={res_fk_mw['as_p0_pct']:.1f}% P1={res_fk_mw['as_p1_pct']:.1f}%) | "
        f"UpgFP1={res_fk_mw['upg_farm_p1']:.2f} 20+={res_fk_mw['max_20_plus']:.2f} 30+={res_fk_mw['max_30_plus']:.2f} "
        f"SMFC={res_fk_mw['smfc_acts']:.2f} GZ={res_fk_mw['gz_acts']:.2f} AvgR={res_fk_mw['avg_r']:.2f} "
        f"R20+={res_fk_mw['r20_pct']:.1f}% R25+={res_fk_mw['r25_pct']:.1f}% "
        f"W={res_fk_mw['wait1_pct']:.0f}/{res_fk_mw['wait4_pct']:.0f}/{res_fk_mw['wait12_pct']:.0f}%",
        flush=True,
    )

    bseed += 1
    res_fk_c3 = eval_v5_vs_v4_mirrored(
        m_3b, False, v4_models_cache["c3_t256_fork25"], EVAL_SEEDS, device, amp_dtype, v5_s2r, v4_s2r,
        boot_seed=bseed, max_ticks=MAX_TICKS_FORK, fork_snaps=fork_snaps,
    )
    fork_results["c3_t256_fork25"] = res_fk_c3
    print(
        f"  -> 3B vs c3_t256_fork25 (FORK): {res_fk_c3['wdl']:10s} ({res_fk_c3['score_pct']:5.2f}% "
        f"[{res_fk_c3['ci_lo_pct']:4.1f}%, {res_fk_c3['ci_hi_pct']:4.1f}%] | P0={res_fk_c3['as_p0_pct']:.1f}% P1={res_fk_c3['as_p1_pct']:.1f}%) | "
        f"UpgFP1={res_fk_c3['upg_farm_p1']:.2f} 20+={res_fk_c3['max_20_plus']:.2f} 30+={res_fk_c3['max_30_plus']:.2f} "
        f"SMFC={res_fk_c3['smfc_acts']:.2f} GZ={res_fk_c3['gz_acts']:.2f} AvgR={res_fk_c3['avg_r']:.2f} "
        f"R20+={res_fk_c3['r20_pct']:.1f}% R25+={res_fk_c3['r25_pct']:.1f}% "
        f"W={res_fk_c3['wait1_pct']:.0f}/{res_fk_c3['wait4_pct']:.0f}/{res_fk_c3['wait12_pct']:.0f}%",
        flush=True,
    )

    eval_wall_s = time.perf_counter() - t_eval0

    report = {
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sim_hash": sim_hash,
        "sim_physics_version": str(btdb_env.SIM_PHYSICS_VERSION),
        "eval_seeds": [EVAL_SEEDS[0], EVAL_SEEDS[-1]],
        "bootstrap_resamples": BOOT_RESAMPLES,
        "eval_wall_s": round(eval_wall_s, 2),
        "config": {
            "init_ckpt": "checkpoints_phase3a/v5_multiwait/latest.pt",
            "save_dir": "checkpoints_phase3b/v5_mw_search_fork25",
            "league_dir": "checkpoints_phase3b/v5_pool",
            "spatial_arch": "oracle_ptr",
            "enable_multi_wait": True,
            "disable_reserve": True,
            "sim2real": True,
            "mode": 23,
            "pfsp_mode": "hard",
            "league_frac": 0.5,
            "cycle_updates": 250,
            "num_envs": args.num_envs,
            "rollout_steps": args.rollout_steps,
            "gamma": 1.0,
            "gae_lambda": 0.995,
            "shaping": 0.0,
            "ent_coef": [0.0025, 0.0004],
            "sub_ent_mult": 0.05,
            "fork_archive": "data/fork_archives/offside_v2026_4_r16_28_train.btdbarch",
            "fork_prob": 0.25,
            "fork_burnin": 8,
            "search_every": args.search_every,
            "search_roots": args.search_roots,
            "search_k": args.search_k,
            "search_r": args.search_r,
            "search_h": args.search_h,
            "search_distill_steps": args.search_distill_steps,
            "seed": args.seed,
            "updates_target": args.updates,
            "max_wall_seconds": args.max_wall_seconds,
        },
        "training": train_meta,
        "bots_10": _strip_internal(bot_results),
        "bots_pooled": pooled_bots,
        "v5_progression_h2h": _strip_internal(v5_h2h_results),
        "v4_champions": _strip_internal(v4_results),
        "v4_pooled": pooled_v4,
        "heldout_fork_info": fork_info,
        "heldout_fork_h2h": _strip_internal(fork_results),
    }

    hdr = "| Matchup | W-D-L | (W+0.5D)/N [95% Boot CI] | UpgFP1/g | Max 2-0+/g | Max 3-0+/g | SMFC/g | GZ/g | AvgR | R20+% | R25+% | Wait(1/4/12)% |"
    sep = "| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |"
    wp = train_meta["last_wait_pct"]
    md: List[str] = [
        "# Phase 3B: V5 Semi-MDP (`Multi-Wait`) + Inline Gumbel CRN Search + 25% `v2026.4` Forks Scorecard",
        "",
        f"- **Timestamp (UTC):** `{report['timestamp_utc']}` | **Eval Wall:** `{eval_wall_s:.1f}s`",
        f"- **Provenance:** `sim_hash={sim_hash}` | `version={btdb_env.SIM_PHYSICS_VERSION}`",
        f"- **Training Config:** init from `checkpoints_phase3a/v5_multiwait/latest.pt`, `oracle_ptr`, `Multi-Wait (1/4/12)`, `disable_reserve=True`, `sim2real=True`, `mode=23`, `pfsp=hard`, `cycle_updates=250`, isolated pool `checkpoints_phase3b/v5_pool/` (seeded: `v5_wait1.pt`, `v5_multiwait.pt`), `gamma=1.0`, `gae_lambda=0.995`, `shaping=0.0`, `ent=0.0025->0.0004`, `sub_ent=0.05`, `fork_prob=0.25` (`offside_v2026_4_r16_28_train.btdbarch`, burnin=`8`), inline Gumbel CRN search `every={args.search_every}, B={args.search_roots}, K={args.search_k}, R={args.search_r}, H={args.search_h}`.",
        f"- **Eval Protocol:** `200` fresh unused matched seeds (`100001..100200`), native `T=1.0`, `sim2real=True`, paired-by-seed bootstrap 95% CIs (`{BOOT_RESAMPLES}` resamples).",
        "",
        "## Training Summary",
        "",
        "| Model | Updates | Wall (s) | Env Game Ticks | Awake Decisions | Mean Horizon (s) | Mean dt/dec | Search Calls (mean s / mean Q_spread) | Final Wait(1/4/12)% |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |",
        f"| `v5_mw_search_fork25` | {train_meta['updates']} | {train_meta['wall_s']:.1f} | "
        f"{train_meta['total_env_game_ticks']:,} | {train_meta['total_awake_decisions']:,} | "
        f"**{train_meta['mean_rollout_game_s']:.1f}s** (last {train_meta['last_rollout_game_s']:.1f}s) | "
        f"{train_meta['mean_dt']:.2f} | {train_meta['search_calls']} ({train_meta['search_mean_s']:.2f}s / {train_meta['search_mean_q_spread']:.4f}) | "
        f"{wp[0]:.1f}/{wp[1]:.1f}/{wp[2]:.1f}% |",
        "",
        "## 1. 10-Bot Gauntlet (`200` Fresh Seeds/Bot = `2,000` Games)",
        "",
        hdr, sep,
    ]
    for bot_name in DEFAULT_BOT_POOL:
        md.append(_fmt_cell_row(f"`v5_3b` vs `{bot_name}`", bot_results[bot_name]))
    md.append(_fmt_cell_row("**`v5_3b` Pooled 10-Bot (2000g)**", pooled_bots))

    md.extend([
        "",
        "## 2. V5 Progression H2H (`200` Matched Seeds x `2` Seats = `400` Mirrored Games/Cell)",
        "",
        hdr, sep,
    ])
    for opp_name in ("v5_multiwait", "v5_wait1"):
        c = v5_h2h_results[opp_name]
        md.append(_fmt_cell_row(f"`v5_3b` vs `{opp_name}` (P0={c['as_p0_pct']:.1f}%, P1={c['as_p1_pct']:.1f}%)", c))

    md.extend([
        "",
        "## 3. Cross-Architecture H2H vs. Mature V4 Champions (`step_mixed_v4_v5_into_bf16`, `400` Mirrored Games/Cell)",
        "",
        hdr, sep,
    ])
    for v4_name, _, _ in V4_BENCHMARKS:
        c = v4_results[v4_name]
        md.append(_fmt_cell_row(f"`v5_3b` vs `{v4_name}` (P0={c['as_p0_pct']:.1f}%, P1={c['as_p1_pct']:.1f}%)", c))
    md.append(_fmt_cell_row("**`v5_3b` Pooled vs V4 (1600g)**", pooled_v4))

    md.extend([
        "",
        f"## 4. Held-Out Episode-Split `R16-R28` Fork Eval (`{fork_info['eval_archive']}`, `{fork_info['selected_base_snaps']}` Base Snaps x `2` Seats = `400` Mirrored Games/Cell)",
        "",
        f"- **Strata:** `{fork_info['selected_strata']}` | **Unique Held-Out Episodes:** `{fork_info['selected_unique_episodes']}` | `max_ticks={MAX_TICKS_FORK}`",
        "",
        hdr, sep,
    ])
    for fk_opp in ("v5_multiwait", "c3_t256_fork25"):
        c = fork_results[fk_opp]
        md.append(_fmt_cell_row(f"`v5_3b` vs `{fk_opp}` [FORK] (P0={c['as_p0_pct']:.1f}%, P1={c['as_p1_pct']:.1f}%)", c))

    (out_dir / "scorecard.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (out_dir / "scorecard.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[PHASE 3B DONE] Saved {out_dir / 'scorecard.md'} and {out_dir / 'scorecard.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
