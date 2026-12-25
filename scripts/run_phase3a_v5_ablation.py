"""
Phase 3A: V5 Pure-RL `Wait1` vs. `Multi-Wait (Wait1/4/12)` Ablation Runner & Evaluator.

Trains two matched pure-RL V5 `oracle_ptr` arms from scratch (seed 7301, mode 23, sim2real,
zero shaping, hard PFSP, lowered entropy, Reserve disabled, no Gumbel search):
  1. `v5_wait1`     : `--wait1-only`       -> checkpoints_phase3a/v5_wait1/latest.pt
  2. `v5_multiwait` : `--enable-multi-wait` -> checkpoints_phase3a/v5_multiwait/latest.pt
     (capped cleanly at `v5_wait1`'s exact wall-clock budget, with full awake-horizon rollout fix!)

Then evaluates BOTH arms on 200 fresh seeds (`99801..100000`, mirrored x2 seats = 400 games/cell
for H2H & V4 champions; 200 seeds/bot for the 10-bot gauntlet) against:
  - Direct H2H (`v5_multiwait` vs `v5_wait1`)
  - V4 champions (`v4_macro_v1`, `c2_a_lam095`, `c3_t256_fork25`, and benchmark-only `baked_W`)
    via native `step_mixed_v4_v5_into_bf16`
  - 10-bot benchmark (`Grandmaster`, `GreedyBot`, `ProFarm`, `FarmAllOut`, `NFM`, `HFI`, `NFI`, `TFW`, `CBM`, `NIV`)

Writes:
  - logs/phase3a_v5_ablation/scorecard.md
  - logs/phase3a_v5_ablation/scorecard.json
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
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
from scripts.eval_v5_scoreboard import BOT_MODE_REGISTRY, DEFAULT_BOT_POOL, wilson_ci

# Historical Phase 3A ran on v2026.4; accept both historical v2026.4 and current v2026.5 parity hashes.
HISTORICAL_SIM_HASH_V2026_4 = "f27207811e27c047313f4a43ca43daf1e2b7b95996af71b18ce0527c1ccd1abc"
EXPECTED_SIM_HASH = "1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7"
ACCEPTED_SIM_HASHES = {HISTORICAL_SIM_HASH_V2026_4, EXPECTED_SIM_HASH}

V4_BENCHMARKS: List[Tuple[str, str, bool]] = [
    ("v4_macro_v1", "checkpoints_macro_v1/v4_macro_v1/spatial_latest.pt", True),
    ("c2_a_lam095", "checkpoints_phase2_c2/c2_a_lam095/spatial_latest.pt", True),
    ("c3_t256_fork25", "checkpoints_phase2_c3/c3_t256_fork25/spatial_latest.pt", True),
    ("baked_W (bench)", "checkpoints_step0/v4_bc_weighted_baked.pt", True),
]

EVAL_SEEDS: List[int] = list(range(99801, 100001))  # 200 fresh seeds


def _run_arm_training(
    arm_name: str,
    save_dir: Path,
    league_dir: Path,
    log_file: Path,
    wait1_only: bool,
    updates: int,
    num_envs: int,
    rollout_steps: int,
    seed: int,
    max_wall_seconds: float = 0.0,
) -> Dict[str, Any]:
    save_dir.mkdir(parents=True, exist_ok=True)
    league_dir.mkdir(parents=True, exist_ok=True)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    metrics_jsonl = save_dir / "train_metrics.jsonl"
    if metrics_jsonl.exists():
        metrics_jsonl.unlink()

    cmd = [
        sys.executable,
        str(REPO_ROOT / "rl" / "train_v5.py"),
        "--spatial-arch", "oracle_ptr",
        "--save-dir", str(save_dir),
        "--league-dir", str(league_dir),
        "--log-jsonl", str(metrics_jsonl),
        "--log-file", str(log_file),
        "--run-name", f"phase3a_{arm_name}",
        "--num-envs", str(num_envs),
        "--rollout-steps", str(rollout_steps),
        "--updates", str(updates),
        "--minibatches", "8",
        "--ppo-epochs", "2",
        "--mode", "23",
        "--sim2real",
        "--disable-reserve",
        "--gamma", "1.0",
        "--gae-lambda", "0.995",
        "--shaping", "0.0",
        "--pfsp-mode", "hard",
        "--league-frac", "0.5",
        "--cycle-updates", "100",
        "--ent-coef", "0.004",
        "--ent-coef-end", "0.0005",
        "--sub-ent-mult", "0.05",
        "--lr", "3e-4",
        "--lr-end", "5e-5",
        "--critic-lr", "5e-4",
        "--target-kl", "0.02",
        "--search-every", "0",
        "--log-every", "10",
        "--save-every", "50",
        "--seed", str(seed),
    ]
    if wait1_only:
        cmd.append("--wait1-only")
    else:
        cmd.extend(["--enable-multi-wait", "--rollout-cap-mult", "4.0"])
    if max_wall_seconds > 0.0:
        cmd.extend(["--max-wall-seconds", f"{max_wall_seconds:.2f}"])

    print(f"\n[PHASE 3A TRAIN] Starting {arm_name} (wait1_only={wait1_only}, updates={updates}, wall_cap={max_wall_seconds:.1f}s)...", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), check=False)
    wall_s = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Training failed for {arm_name} with return code {proc.returncode}")

    return _summarize_train_metrics(arm_name, save_dir, wall_s)


def _summarize_train_metrics(arm_name: str, save_dir: Path, measured_wall_s: float = 0.0) -> Dict[str, Any]:
    metrics_jsonl = save_dir / "train_metrics.jsonl"
    rows = [json.loads(ln) for ln in metrics_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    ckpt = torch.load(save_dir / "latest.pt", map_location="cpu", weights_only=False)
    last = rows[-1] if rows else {}
    return {
        "arm": arm_name,
        "ckpt_path": str(save_dir / "latest.pt"),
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
        "wait1_only": bool(ckpt.get("wait1_only", False)),
        "disable_reserve": bool(ckpt.get("disable_reserve", True)),
        "sim_hash": str(ckpt.get("sim_hash", "")),
    }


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
      - `max_farms_20`: max simultaneous >= 2-0 Farms (path1 >= 2 => tw[..., 6] >= 0.45)
      - `max_farms`: max simultaneous Farms (any tier)
      - `upg_farm_p1`: count of UpgradePath1 (type 6) targeting a present BananaFarm slot
      - `smfc_acts`: count of ActivateAbility (type 16) targeting a present DartMonkey slot
      - `max_smfc_built`: max simultaneous x-4 Dart Monkeys (path2 == 4 => tw[..., 7] >= 0.95)
      - `action_hist` over awake active steps (for Wait1 / Wait4 / Wait12 distribution)
    """
    B = obs_priv_g.shape[0]
    tw = obs_priv_g[:, OWN_TOWERS_START:OWN_TOWERS_END].view(B, NUM_TOWER_SLOTS, TOWER_FEAT_DIM).float()
    present = tw[..., 0] > 0.5
    is_dart = present & (tw[..., 1] > 0.5)
    is_farm = present & (tw[..., 2] > 0.5)
    is_farm_20 = is_farm & (tw[..., 6] >= 0.45)
    is_smfc_tower = is_dart & (tw[..., 7] >= 0.95)

    cur_f = is_farm.sum(dim=-1).cpu().numpy().astype(np.int32)
    cur_f20 = is_farm_20.sum(dim=-1).cpu().numpy().astype(np.int32)
    cur_smfc_t = is_smfc_tower.sum(dim=-1).cpu().numpy().astype(np.int32)
    np.maximum(counters["max_farms"], cur_f * active_mask, out=counters["max_farms"])
    np.maximum(counters["max_farms_20"], cur_f20 * active_mask, out=counters["max_farms_20"])
    np.maximum(counters["max_smfc_built"], cur_smfc_t * active_mask, out=counters["max_smfc_built"])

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

    # Exact ActSMFC (at == 16 targeting Dart slot)
    ab_idx = np.flatnonzero(act_aw & (at_np == 16))
    if ab_idx.size > 0:
        slots = np.clip(arg1_np[ab_idx], 0, NUM_TOWER_SLOTS - 1)
        is_dart_cpu = is_dart.cpu().numpy()
        hits = is_dart_cpu[ab_idx, slots]
        counters["smfc_acts"][ab_idx[hits]] += 1

    return int(a_sub.size)


def _summarize_cell(
    wins: int,
    draws: int,
    losses: int,
    rounds_list: List[int],
    game_stats: Dict[str, List[float]],
    action_hist: np.ndarray,
    total_awake_steps: int,
) -> Dict[str, Any]:
    n = wins + draws + losses
    score, lo, hi = wilson_ci(wins + 0.5 * draws, n)
    r_arr = np.asarray(rounds_list, dtype=np.float64) if rounds_list else np.zeros(1, dtype=np.float64)
    denom = max(total_awake_steps, 1)

    def _m(k: str) -> float:
        vs = game_stats[k]
        return float(np.mean(vs)) if vs else 0.0

    return {
        "n": int(n),
        "wins": int(wins),
        "draws": int(draws),
        "losses": int(losses),
        "wdl": f"{wins}-{draws}-{losses}",
        "score_pct": round(100.0 * score, 2),
        "ci_lo_pct": round(100.0 * lo, 2),
        "ci_hi_pct": round(100.0 * hi, 2),
        "upg_farm_p1": round(_m("upg_farm_p1"), 3),
        "max_20_plus": round(_m("max_farms_20"), 3),
        "max_farms": round(_m("max_farms"), 3),
        "smfc_acts": round(_m("smfc_acts"), 3),
        "max_smfc_built": round(_m("max_smfc_built"), 3),
        "avg_r": round(float(np.mean(r_arr)) if n > 0 else 0.0, 2),
        "r18_pct": round(100.0 * float(np.sum(r_arr >= 18.0)) / max(n, 1), 2) if n > 0 else 0.0,
        "r20_pct": round(100.0 * float(np.sum(r_arr >= 20.0)) / max(n, 1), 2) if n > 0 else 0.0,
        "wait1_pct": round(100.0 * float(action_hist[0]) / denom, 2),
        "wait4_pct": round(100.0 * float(action_hist[1]) / denom, 2),
        "wait12_pct": round(100.0 * float(action_hist[2]) / denom, 2),
        "total_awake_steps": int(total_awake_steps),
    }


def eval_v5_vs_bot_seeded(
    model: Any,
    wait1_only: bool,
    bot_mode: int,
    seeds: List[int],
    device: torch.device,
    amp_dtype: torch.dtype,
    v5_s2r_mask: torch.Tensor,
    frame_skip: int = 6,
    max_ticks: int = 20000,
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
    rnd_np = np.empty((B,), dtype=np.int32)
    win_np = np.empty((B,), dtype=np.int32)
    aw_np = np.ones((B,), dtype=np.uint8)
    dt_np = np.ones((B,), dtype=np.uint8)
    mids_np = np.empty((B,), dtype=np.int64)

    env.reset_v5_into_bf16(obs_np, tm_np, pm_np, place_mode="oracle_ptr", cand_bits_p0=cand_np, map_ids=mids_np)
    env.reseed_env_opponents(seeds)
    h = model.init_hidden(B, device, dtype=amp_dtype)

    finished = np.zeros(B, dtype=bool)
    stat_keys = ("max_farms", "max_farms_20", "upg_farm_p1", "smfc_acts", "max_smfc_built")
    counters = {k: np.zeros(B, dtype=np.int32) for k in stat_keys}
    game_stats: Dict[str, List[float]] = {k: [] for k in stat_keys}
    action_hist = np.zeros((V5_NUM_TYPES,), dtype=np.int64)
    total_awake = 0
    wins = draws = losses = 0
    rounds_list: List[int] = []
    max_steps = (max_ticks // frame_skip) + 32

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
            d_mask = done_np > 0.5
            if d_mask.any():
                just = d_mask & (~finished)
                for i in np.flatnonzero(just):
                    finished[i] = True
                    rounds_list.append(int(rnd_np[i]))
                    wc = int(win_np[i])
                    if wc > 0:
                        wins += 1
                    elif wc < 0:
                        losses += 1
                    else:
                        draws += 1
                    for k in stat_keys:
                        game_stats[k].append(float(counters[k][i]))
                h[:, torch.from_numpy(d_mask).to(device), :] = 0.0
            if finished.all():
                break

    return _summarize_cell(wins, draws, losses, rounds_list, game_stats, action_hist, total_awake)


def eval_v5_vs_v5_h2h_mirrored(
    model_a: Any,
    wait1_a: bool,
    model_b: Any,
    wait1_b: bool,
    seeds: List[int],
    device: torch.device,
    amp_dtype: torch.dtype,
    v5_s2r_mask: torch.Tensor,
    frame_skip: int = 6,
    max_ticks: int = 20000,
) -> Dict[str, Any]:
    """Mirrored 2xlen(seeds) H2H returning full telemetry for BOTH A and B."""
    B = len(seeds)
    bm64 = _make_bit_masks_64(device)
    bm24 = _make_bit_masks_24(device)
    bm16 = _make_bit_masks_16(device)
    v4_sw, tail_sw = _make_v5_swap_cols(device)
    stat_keys = ("max_farms", "max_farms_20", "upg_farm_p1", "smfc_acts", "max_smfc_built")

    a_wins = a_draws = a_losses = 0
    rounds_all: List[int] = []
    stats_a: Dict[str, List[float]] = {k: [] for k in stat_keys}
    stats_b: Dict[str, List[float]] = {k: [] for k in stat_keys}
    hist_a = np.zeros((V5_NUM_TYPES,), dtype=np.int64)
    hist_b = np.zeros((V5_NUM_TYPES,), dtype=np.int64)
    aw_tot_a = 0
    aw_tot_b = 0
    seat_scores = []

    for half_idx, a_is_p0 in enumerate((True, False)):
        torch.manual_seed(seeds[0] + 10007 * (half_idx + 1))
        env = btdb_env.VecOffsideEnv(
            "data", B, frame_skip, max_ticks, 0, 0.0, False, ["data/maps/offside.toml"], 0, True, False, seeds[0]
        )
        env.set_disable_reserve(True)
        # Keep Wait4/12 enabled in Rust and enforce wait1_only per-seat on GPU masks!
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
        rnd_np = np.empty((B,), dtype=np.int32)
        win_np = np.empty((B,), dtype=np.int32)
        aw0_np = np.ones((B,), dtype=np.uint8)
        dt0_np = np.ones((B,), dtype=np.uint8)
        aw1_np = np.ones((B,), dtype=np.uint8)
        dt1_np = np.ones((B,), dtype=np.uint8)
        mids_np = np.empty((B,), dtype=np.int64)

        env.reset_v5_into_bf16(
            obs0_np, tm0_np, pm0_np, place_mode="oracle_ptr", cand_bits_p0=cand0_np,
            obs_p1=obs1_np, type_mask_p1=tm1_np, ptr_mask_p1=pm1_np, cand_bits_p1=cand1_np, map_ids=mids_np,
        )
        env.reseed_env_opponents(seeds)
        h0 = m0.init_hidden(B, device, dtype=amp_dtype)
        h1 = m1.init_hidden(B, device, dtype=amp_dtype)

        finished = np.zeros(B, dtype=bool)
        c0 = {k: np.zeros(B, dtype=np.int32) for k in stat_keys}
        c1 = {k: np.zeros(B, dtype=np.int32) for k in stat_keys}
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
                    aw_tot_b += _track_v5_step_telemetry(o1_priv, out1["at_np"], out1["arg1_np"], ~finished, aw1_b, c1, hist_b)
                else:
                    aw_tot_b += _track_v5_step_telemetry(o0_priv, out0["at_np"], out0["arg1_np"], ~finished, aw0_b, c0, hist_b)
                    aw_tot_a += _track_v5_step_telemetry(o1_priv, out1["at_np"], out1["arg1_np"], ~finished, aw1_b, c1, hist_a)

                env.step_v5_into_bf16(
                    out0["at_np"], out0["arg1_np"], out0["arg2_np"],
                    out1["at_np"], out1["arg1_np"], out1["arg2_np"],
                    obs0_np, tm0_np, pm0_np, rew_np, done_np, rnd_np, win_np, aw0_np, dt0_np,
                    place_mode="oracle_ptr", cand_bits_p0=cand0_np,
                    obs_p1=obs1_np, type_mask_p1=tm1_np, ptr_mask_p1=pm1_np, cand_bits_p1=cand1_np,
                    awake_p1=aw1_np, dt_p1=dt1_np, map_ids=mids_np,
                )
                d_mask = done_np > 0.5
                if d_mask.any():
                    just = d_mask & (~finished)
                    for i in np.flatnonzero(just):
                        finished[i] = True
                        rounds_all.append(int(rnd_np[i]))
                        wc = int(win_np[i])
                        awc = wc if a_is_p0 else -wc
                        if awc > 0:
                            a_wins += 1; hw += 1
                        elif awc < 0:
                            a_losses += 1; hl += 1
                        else:
                            a_draws += 1; hd += 1
                        ca, cb = (c0, c1) if a_is_p0 else (c1, c0)
                        for k in stat_keys:
                            stats_a[k].append(float(ca[k][i]))
                            stats_b[k].append(float(cb[k][i]))
                    dg = torch.from_numpy(d_mask).to(device)
                    h0[:, dg, :] = 0.0
                    h1[:, dg, :] = 0.0
                if finished.all():
                    break
        seat_scores.append(round(100.0 * (hw + 0.5 * hd) / max(hw + hd + hl, 1), 2))

    res_a = _summarize_cell(a_wins, a_draws, a_losses, rounds_all, stats_a, hist_a, aw_tot_a)
    res_b = _summarize_cell(a_losses, a_draws, a_wins, rounds_all, stats_b, hist_b, aw_tot_b)
    res_a["as_p0_pct"] = seat_scores[0]
    res_a["as_p1_pct"] = seat_scores[1]
    return {"a_vs_b": res_a, "b_vs_a": res_b}


def eval_v5_vs_v4_mirrored(
    v5_model: Any,
    wait1_only: bool,
    v4_model: Any,
    seeds: List[int],
    device: torch.device,
    amp_dtype: torch.dtype,
    v5_s2r_mask: torch.Tensor,
    v4_s2r_mask: torch.Tensor,
    frame_skip: int = 6,
    max_ticks: int = 20000,
) -> Dict[str, Any]:
    """Mirrored 2xlen(seeds) V5 vs V4 evaluation via `step_mixed_v4_v5_into_bf16`."""
    B = len(seeds)
    bm64 = _make_bit_masks_64(device)
    bm24 = _make_bit_masks_24(device)
    bm16 = _make_bit_masks_16(device)
    stat_keys = ("max_farms", "max_farms_20", "upg_farm_p1", "smfc_acts", "max_smfc_built")

    v5_wins = draws = v4_wins = 0
    rounds_all: List[int] = []
    game_stats: Dict[str, List[float]] = {k: [] for k in stat_keys}
    action_hist = np.zeros((V5_NUM_TYPES,), dtype=np.int64)
    total_awake = 0
    seat_scores = []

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
        rnd_np = np.empty((B,), dtype=np.int32)
        win_np = np.empty((B,), dtype=np.int32)
        aw0_np = np.ones((B,), dtype=np.uint8)
        aw1_np = np.ones((B,), dtype=np.uint8)
        mids_np = np.empty((B,), dtype=np.int64)

        env.reset_v5_into_bf16(
            obs0_np, tm0_np, pm0_np, place_mode="oracle_ptr", cand_bits_p0=cand0_np,
            obs_p1=obs1_np, type_mask_p1=tm1_np, ptr_mask_p1=pm1_np, cand_bits_p1=cand1_np, map_ids=mids_np,
        )
        env.reseed_env_opponents(seeds)
        h_v5 = v5_model.init_hidden(B, device, dtype=amp_dtype)
        h_v4 = v4_model.init_hidden(B, device, dtype=amp_dtype)

        finished = np.zeros(B, dtype=bool)
        counters = {k: np.zeros(B, dtype=np.int32) for k in stat_keys}
        hw = hd = hl = 0
        v5_pi = 0 if v5_is_p0 else 1
        v4_pi = 1 if v5_is_p0 else 0
        max_steps = (max_ticks // frame_skip) + 32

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
                d_mask = done_np > 0.5
                if d_mask.any():
                    just = d_mask & (~finished)
                    for i in np.flatnonzero(just):
                        finished[i] = True
                        rounds_all.append(int(rnd_np[i]))
                        wc = int(win_np[i])
                        v5_wc = wc if v5_is_p0 else -wc
                        if v5_wc > 0:
                            v5_wins += 1; hw += 1
                        elif v5_wc < 0:
                            v4_wins += 1; hl += 1
                        else:
                            draws += 1; hd += 1
                        for k in stat_keys:
                            game_stats[k].append(float(counters[k][i]))
                    dg = torch.from_numpy(d_mask).to(device)
                    h_v5[:, dg, :] = 0.0
                    h_v4[:, dg, :] = 0.0
                if finished.all():
                    break
        seat_scores.append(round(100.0 * (hw + 0.5 * hd) / max(hw + hd + hl, 1), 2))

    res = _summarize_cell(v5_wins, draws, v4_wins, rounds_all, game_stats, action_hist, total_awake)
    res["as_p0_pct"] = seat_scores[0]
    res["as_p1_pct"] = seat_scores[1]
    return res


def _fmt_cell_row(label: str, c: Dict[str, Any]) -> str:
    return (
        f"| {label} | {c['wdl']} | **{c['score_pct']:5.2f}%** [{c['ci_lo_pct']:4.1f}%, {c['ci_hi_pct']:4.1f}%] | "
        f"{c['upg_farm_p1']:.2f} | {c['max_20_plus']:.2f} | {c['smfc_acts']:.2f} | "
        f"{c['avg_r']:.2f} | {c['r20_pct']:4.1f}% | "
        f"{c['wait1_pct']:.1f}/{c['wait4_pct']:.1f}/{c['wait12_pct']:.1f}% |"
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Phase 3A V5 Wait1 vs Multi-Wait Pure-RL Ablation")
    p.add_argument("--updates", type=int, default=450)
    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--rollout-steps", type=int, default=128)
    p.add_argument("--seed", type=int, default=7301)
    p.add_argument("--skip-train", action="store_true")
    p.add_argument("--out-dir", default="logs/phase3a_v5_ablation")
    args = p.parse_args(argv)

    sim_hash = str(btdb_env.sim_hash("data", ["data/maps/offside.toml"]))
    assert sim_hash in ACCEPTED_SIM_HASHES, f"Unexpected sim_hash: {sim_hash} not in {sorted(ACCEPTED_SIM_HASHES)}"

    ckpt_root = REPO_ROOT / "checkpoints_phase3a"
    out_dir = REPO_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    w1_dir = ckpt_root / "v5_wait1"
    mw_dir = ckpt_root / "v5_multiwait"

    # 1. Training
    if args.skip_train:
        train_w1 = _summarize_train_metrics("v5_wait1", w1_dir)
        train_mw = _summarize_train_metrics("v5_multiwait", mw_dir)
    else:
        train_w1 = _run_arm_training(
            "v5_wait1", w1_dir, ckpt_root / "v5_wait1_league", out_dir / "train_v5_wait1.log",
            wait1_only=True, updates=args.updates, num_envs=args.num_envs,
            rollout_steps=args.rollout_steps, seed=args.seed, max_wall_seconds=0.0,
        )
        # Strictly cap v5_multiwait at v5_wait1's wall-clock budget for fair comparison!
        train_mw = _run_arm_training(
            "v5_multiwait", mw_dir, ckpt_root / "v5_multiwait_league", out_dir / "train_v5_multiwait.log",
            wait1_only=False, updates=args.updates, num_envs=args.num_envs,
            rollout_steps=args.rollout_steps, seed=args.seed, max_wall_seconds=float(train_w1["wall_s"]),
        )

    # 2. Evaluation on 200 fresh seeds (99801..100000)
    print("\n[PHASE 3A EVAL] Loading models for 200-seed mirrored evaluation (99801..100000)...", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    v5_s2r = build_v5_sim2real_mask(V5_OBS_DIM, device, amp_dtype)
    v4_s2r = build_v4_sim2real_mask(V4_OBS_DIM, device, amp_dtype)

    m_w1, _ = load_v5_model(str(w1_dir / "latest.pt"), device, expected_sim_hash=sim_hash)
    m_w1 = m_w1.to(device=device, dtype=amp_dtype).eval()
    m_mw, _ = load_v5_model(str(mw_dir / "latest.pt"), device, expected_sim_hash=sim_hash)
    m_mw = m_mw.to(device=device, dtype=amp_dtype).eval()
    if device.type == "cuda":
        m_w1.gru.flatten_parameters()
        m_mw.gru.flatten_parameters()

    t_eval0 = time.perf_counter()

    # 2a. Direct H2H: v5_multiwait vs v5_wait1 (400 mirrored games)
    print("[EVAL 1/3] Direct H2H: v5_multiwait vs v5_wait1 (200 seeds x 2 seats = 400 games)...", flush=True)
    h2h = eval_v5_vs_v5_h2h_mirrored(m_mw, False, m_w1, True, EVAL_SEEDS, device, amp_dtype, v5_s2r)
    print(
        f"  -> v5_multiwait vs v5_wait1: {h2h['a_vs_b']['wdl']} ({h2h['a_vs_b']['score_pct']:.2f}% "
        f"[{h2h['a_vs_b']['ci_lo_pct']:.1f}%, {h2h['a_vs_b']['ci_hi_pct']:.1f}%]) | "
        f"AvgR={h2h['a_vs_b']['avg_r']:.2f} R20+={h2h['a_vs_b']['r20_pct']:.1f}%",
        flush=True,
    )

    # 2b. V4 Champions via step_mixed_v4_v5_into_bf16 (400 mirrored games/cell)
    print("[EVAL 2/3] Cross-Arch H2H vs V4 Champions (200 seeds x 2 seats = 400 games/cell)...", flush=True)
    v4_results: Dict[str, Dict[str, Any]] = {"v5_wait1": {}, "v5_multiwait": {}}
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
        for arm_name, v5_m, w1_flag in (("v5_wait1", m_w1, True), ("v5_multiwait", m_mw, False)):
            res = eval_v5_vs_v4_mirrored(v5_m, w1_flag, v4_m, EVAL_SEEDS, device, amp_dtype, v5_s2r, v4_s2r)
            v4_results[arm_name][v4_name] = res
            print(
                f"  -> {arm_name:12s} vs {v4_name:16s}: {res['wdl']:10s} ({res['score_pct']:5.2f}% "
                f"[{res['ci_lo_pct']:4.1f}%, {res['ci_hi_pct']:4.1f}%]) | "
                f"UpgFP1={res['upg_farm_p1']:.2f} Max20+={res['max_20_plus']:.2f} SMFC={res['smfc_acts']:.2f} "
                f"AvgR={res['avg_r']:.2f} R20+={res['r20_pct']:.1f}% W={res['wait1_pct']:.0f}/{res['wait4_pct']:.0f}/{res['wait12_pct']:.0f}%",
                flush=True,
            )

    # 2c. 10-Bot Gauntlet (200 fresh seeds per bot)
    print("[EVAL 3/3] 10-Bot Gauntlet (200 fresh seeds/bot)...", flush=True)
    bot_results: Dict[str, Dict[str, Any]] = {"v5_wait1": {}, "v5_multiwait": {}}
    for bot_name in DEFAULT_BOT_POOL:
        _, bot_mode = BOT_MODE_REGISTRY[bot_name.lower()]
        for arm_name, v5_m, w1_flag in (("v5_wait1", m_w1, True), ("v5_multiwait", m_mw, False)):
            res = eval_v5_vs_bot_seeded(v5_m, w1_flag, bot_mode, EVAL_SEEDS, device, amp_dtype, v5_s2r)
            bot_results[arm_name][bot_name] = res
            print(
                f"  -> {arm_name:12s} vs {bot_name:12s}: {res['wdl']:10s} ({res['score_pct']:5.2f}% "
                f"[{res['ci_lo_pct']:4.1f}%, {res['ci_hi_pct']:4.1f}%]) | "
                f"UpgFP1={res['upg_farm_p1']:.2f} Max20+={res['max_20_plus']:.2f} SMFC={res['smfc_acts']:.2f} "
                f"AvgR={res['avg_r']:.2f} R20+={res['r20_pct']:.1f}% W={res['wait1_pct']:.0f}/{res['wait4_pct']:.0f}/{res['wait12_pct']:.0f}%",
                flush=True,
            )

    eval_wall_s = time.perf_counter() - t_eval0

    # Pooled summaries
    def _pool_cells(cells: List[Dict[str, Any]]) -> Dict[str, Any]:
        w = sum(c["wins"] for c in cells)
        d = sum(c["draws"] for c in cells)
        l = sum(c["losses"] for c in cells)
        n = w + d + l
        sc, lo, hi = wilson_ci(w + 0.5 * d, n)
        tot_aw = max(sum(c["total_awake_steps"] for c in cells), 1)
        w1 = sum(c["wait1_pct"] * c["total_awake_steps"] for c in cells) / tot_aw
        w4 = sum(c["wait4_pct"] * c["total_awake_steps"] for c in cells) / tot_aw
        w12 = sum(c["wait12_pct"] * c["total_awake_steps"] for c in cells) / tot_aw
        return {
            "n": n, "wins": w, "draws": d, "losses": l, "wdl": f"{w}-{d}-{l}",
            "score_pct": round(100.0 * sc, 2), "ci_lo_pct": round(100.0 * lo, 2), "ci_hi_pct": round(100.0 * hi, 2),
            "upg_farm_p1": round(float(np.mean([c["upg_farm_p1"] for c in cells])), 3),
            "max_20_plus": round(float(np.mean([c["max_20_plus"] for c in cells])), 3),
            "smfc_acts": round(float(np.mean([c["smfc_acts"] for c in cells])), 3),
            "avg_r": round(float(np.mean([c["avg_r"] for c in cells])), 2),
            "r20_pct": round(float(np.mean([c["r20_pct"] for c in cells])), 2),
            "wait1_pct": round(w1, 2), "wait4_pct": round(w4, 2), "wait12_pct": round(w12, 2),
        }

    pooled_v4 = {arm: _pool_cells(list(v4_results[arm].values())) for arm in ("v5_wait1", "v5_multiwait")}
    pooled_bots = {arm: _pool_cells(list(bot_results[arm].values())) for arm in ("v5_wait1", "v5_multiwait")}

    report = {
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sim_hash": sim_hash,
        "sim_physics_version": str(btdb_env.SIM_PHYSICS_VERSION),
        "eval_seeds": [EVAL_SEEDS[0], EVAL_SEEDS[-1]],
        "eval_wall_s": round(eval_wall_s, 2),
        "config": {
            "spatial_arch": "oracle_ptr",
            "mode": 23,
            "num_envs": args.num_envs,
            "rollout_steps": args.rollout_steps,
            "seed": args.seed,
            "gamma": 1.0,
            "gae_lambda": 0.995,
            "shaping": 0.0,
            "pfsp_mode": "hard",
            "ent_coef": [0.004, 0.0005],
            "sub_ent_mult": 0.05,
            "disable_reserve": True,
            "sim2real": True,
            "search_every": 0,
        },
        "training": {"v5_wait1": train_w1, "v5_multiwait": train_mw},
        "h2h_multiwait_vs_wait1": h2h,
        "v4_champions": v4_results,
        "v4_pooled": pooled_v4,
        "bots_10": bot_results,
        "bots_pooled": pooled_bots,
    }

    # Build clean Markdown scorecard
    hdr = "| Matchup | W-D-L | (W+0.5D)/N [95% CI] | UpgFarmP1/g | Max 2-0+/g | SMFC/g | AvgR | R20+% | Wait(1/4/12)% |"
    sep = "| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: |"
    md: List[str] = [
        "# Phase 3A: V5 `Wait1` vs. `Multi-Wait (Wait1/4/12)` Pure-RL Ablation Scorecard",
        "",
        f"- **Timestamp (UTC):** `{report['timestamp_utc']}` | **Eval Wall:** `{eval_wall_s:.1f}s`",
        f"- **Provenance:** `sim_hash={sim_hash}` | `version={btdb_env.SIM_PHYSICS_VERSION}`",
        f"- **Shared V5 Config:** `oracle_ptr`, `mode=23`, `N={args.num_envs}`, `T={args.rollout_steps}`, `seed={args.seed}`, `gamma=1.0`, `gae_lambda=0.995`, `shaping=0.0`, `pfsp=hard`, `ent=0.004->0.0005`, `sub_ent=0.05`, `disable_reserve=True`, `sim2real=True`, `search_every=0`",
        f"- **Eval Protocol:** `200` fresh seeds (`99801..100000`), native `T=1.0`, `sim2real=True` (`400` mirrored games/cell for H2H & V4 champions; `200` games/bot for 10-bot gauntlet).",
        "",
        "## Training Summary (Matched Wall-Clock Pure RL)",
        "",
        "| Arm | Updates | Wall (s) | Env Game Ticks | Awake Decisions | Mean Rollout Horizon (s) | Mean dt/dec | Final Train Wait(1/4/12)% |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for arm_k, tr in (("v5_wait1", train_w1), ("v5_multiwait", train_mw)):
        wp = tr["last_wait_pct"]
        md.append(
            f"| `{arm_k}` | {tr['updates']} | {tr['wall_s']:.1f} | {tr['total_env_game_ticks']:,} | "
            f"{tr['total_awake_decisions']:,} | **{tr['mean_rollout_game_s']:.1f}s** (last {tr['last_rollout_game_s']:.1f}s) | "
            f"{tr['mean_dt']:.2f} | {wp[0]:.1f}/{wp[1]:.1f}/{wp[2]:.1f}% |"
        )

    md.extend([
        "",
        "## 1. Direct H2H (`v5_multiwait` vs `v5_wait1`, 400 Mirrored Games)",
        "",
        hdr, sep,
        _fmt_cell_row("`v5_multiwait` (vs `v5_wait1`)", h2h["a_vs_b"]),
        _fmt_cell_row("`v5_wait1` (vs `v5_multiwait`)", h2h["b_vs_a"]),
        "",
        f"- Seat split (`v5_multiwait`): P0=`{h2h['a_vs_b']['as_p0_pct']:.2f}%`, P1=`{h2h['a_vs_b']['as_p1_pct']:.2f}%`.",
        "",
        "## 2. Cross-Architecture H2H vs. V4 Champions (`step_mixed_v4_v5_into_bf16`, 400 Mirrored Games/Cell)",
        "",
        hdr, sep,
    ])
    for v4_name, _, _ in V4_BENCHMARKS:
        md.append(_fmt_cell_row(f"`v5_wait1` vs `{v4_name}`", v4_results["v5_wait1"][v4_name]))
        md.append(_fmt_cell_row(f"`v5_multiwait` vs `{v4_name}`", v4_results["v5_multiwait"][v4_name]))
    md.append(_fmt_cell_row("**`v5_wait1` Pooled vs V4 (1600g)**", pooled_v4["v5_wait1"]))
    md.append(_fmt_cell_row("**`v5_multiwait` Pooled vs V4 (1600g)**", pooled_v4["v5_multiwait"]))

    md.extend([
        "",
        "## 3. 10-Bot Benchmark (`200` Fresh Seeds/Bot, `2,000` Games/Arm)",
        "",
        hdr, sep,
    ])
    for bot_name in DEFAULT_BOT_POOL:
        md.append(_fmt_cell_row(f"`v5_wait1` vs `{bot_name}`", bot_results["v5_wait1"][bot_name]))
        md.append(_fmt_cell_row(f"`v5_multiwait` vs `{bot_name}`", bot_results["v5_multiwait"][bot_name]))
    md.append(_fmt_cell_row("**`v5_wait1` Pooled 10-Bot (2000g)**", pooled_bots["v5_wait1"]))
    md.append(_fmt_cell_row("**`v5_multiwait` Pooled 10-Bot (2000g)**", pooled_bots["v5_multiwait"]))

    md_text = "\n".join(md) + "\n"
    (out_dir / "scorecard.md").write_text(md_text, encoding="utf-8")
    (out_dir / "scorecard.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {out_dir / 'scorecard.md'} and {out_dir / 'scorecard.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
