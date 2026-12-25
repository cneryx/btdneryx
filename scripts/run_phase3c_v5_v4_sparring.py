"""
Phase 3C: V5 Semi-MDP (`Multi-Wait`) + Inline Gumbel CRN Search + 25% `v2026.4` Forks
+ Frozen Mature V4 Sparring inside V5's PFSP Pool (`scripts/run_phase3c_v5_v4_sparring.py`).

Hard Rules:
  - Frozen simulator (`sim_hash = f27207811e27c047313f4a43ca43daf1e2b7b95996af71b18ce0527c1ccd1abc`,
    `btdb-sim-v2026.4-parity`).
  - Pure RL + inline Gumbel CRN search ONLY (`--shaping 0.0`, zero logit hacks, zero `baked_W` in training).
  - Zero-leakage episode-split `v2026.4` archives ONLY:
      * Train: `data/fork_archives/offside_v2026_4_r16_28_train.btdbarch`
      * Eval:  `data/fork_archives/offside_v2026_4_r16_28_eval.btdbarch`
  - Always reports `W-D-L` and `(W + 0.5*D)/N` with paired-by-seed bootstrap 95% CIs (5,000 resamples).

Stages:
  1. Main V5 Training (`checkpoints_phase3c/v5_3c_sparring/latest.pt`):
     Continues from `checkpoints_phase3b/v5_mw_search_fork25/latest.pt` with isolated
     `checkpoints_phase3c/v5_pool/` (3 V5 seeds) + `checkpoints_phase3c/v4_sparring_pool/` (6 mature V4 models,
     ZERO `baked_W`), `--v4-league-frac 0.375`, `--fork-prob 0.25`, `--search-every 5 --search-h 64`,
     `--updates 1000 --max-wall-seconds 3000`.
  2. Fresh V4 Exploiter Probe (`checkpoints_phase3c/exp_v4_vs_v5_3c/spatial_latest.pt`):
     650-update V4 PPO exploiter (`N=512, T=128, updates=650`, seeded from `c3_t256_fork25`, seed `10301`)
     trained against frozen `v5_3c_sparring` via `step_mixed_v4_v5_into_bf16` (P0=V4, P1=V5).
  3. Comprehensive Eval on 200 fresh unused seeds `100501..100700` (400 mirrored games/cell, native `T=1.0`, `sim2real=True`):
     - Cross-Arch H2H vs Mature V4 Champions (`v4_macro_v1`, `exp_macro`, `c2_a_lam095`, `c3_t256_fork25`, `baked_W`)
     - 10-Bot Gauntlet (`200` games/bot = `2,000` games)
     - V5 Progression H2H (`v5_3b_search`, `v5_multiwait`)
     - Held-Out `R16-R28` Fork Eval (`v5_3b_search`, `c3_t256_fork25`)
     - Fresh `G1` Exploitability Eval (`v5_3c` vs `exp_v4_vs_v5_3c`, `400` mirrored games + round histogram + top sends)

Outputs under `logs/phase3c_v5_v4_sparring/`:
  - `train_v5_3c.log`
  - `train_exp_v4_vs_v5_3c.log`
  - `scorecard.md`
  - `scorecard.json`
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("RAYON_NUM_THREADS", str(max(1, (os.cpu_count() or 12) - 1)))

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import btdb_env
from rl.train_spatial import (
    SPATIAL_NUM_TYPES,
    SPATIAL_WORDS,
    V4_OBS_DIM,
    SpatialDFAGruPolicy,
    _compute_gae_bce_jit,
    _is_critic_param,
    _make_adamw_param_groups,
    _make_bit_masks_64 as _make_v4_bm64,
    _masked_log_softmax_and_sample,
    _masked_logp_and_ent,
    _sync_bf16_copy as _sync_v4_bf16_copy,
    act_spatial_batch,
    apply_sim2real_obs_mask as apply_v4_sim2real,
    build_sim2real_obs_mask as build_v4_sim2real_mask,
    load_spatial_model,
    save_spatial_checkpoint,
    unpack_u64_bits_64,
    unpack_u64_bits_1200,
)
from rl.train_v5 import (
    V5_NUM_PTR_TYPES,
    V5_NUM_TYPES,
    V5_OBS_DIM,
    v5_obs_to_v4_obs,
    V5_ORACLE_K_DEFAULT,
    _make_bit_masks_16,
    _make_bit_masks_24,
    _make_bit_masks_64,
    act_v5_batch,
    apply_sim2real_obs_mask as apply_v5_sim2real,
    build_sim2real_obs_mask as build_v5_sim2real_mask,
    load_v5_model,
)
from scripts.eval_teacher_transfer import V4_ACTION_NAMES
from scripts.eval_v5_scoreboard import BOT_MODE_REGISTRY, DEFAULT_BOT_POOL
from scripts.run_phase3b_v5_search import (
    BOOT_RESAMPLES,
    FRAME_SKIP,
    MAX_TICKS_FORK,
    MAX_TICKS_R1,
    STAT_KEYS,
    _fmt_cell_row,
    _pool_cells_paired,
    _select_stratified_eval_fork_snaps,
    _strip_internal,
    _summarize_cell,
    _track_v5_step_telemetry,
    eval_v5_vs_bot_seeded,
    eval_v5_vs_v4_mirrored,
    eval_v5_vs_v5_mirrored,
)

# Historical Phase 3C ran on v2026.4; accept both historical v2026.4 and current v2026.5 parity hashes.
HISTORICAL_SIM_HASH_V2026_4 = "f27207811e27c047313f4a43ca43daf1e2b7b95996af71b18ce0527c1ccd1abc"
EXPECTED_SIM_HASH = "1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7"
ACCEPTED_SIM_HASHES = {HISTORICAL_SIM_HASH_V2026_4, EXPECTED_SIM_HASH}
ACCEPTED_PHYSICS_VERSIONS = {"btdb-sim-v2026.4-parity", "btdb-sim-v2026.5-parity"}
EXPECTED_PHYSICS_VERSION = "btdb-sim-v2026.5-parity"

TRAIN_FORK_ARCHIVE = REPO_ROOT / "data" / "fork_archives" / "offside_v2026_4_r16_28_train.btdbarch"
EVAL_FORK_ARCHIVE = REPO_ROOT / "data" / "fork_archives" / "offside_v2026_4_r16_28_eval.btdbarch"

PHASE3A_WAIT1 = REPO_ROOT / "checkpoints_phase3a" / "v5_wait1" / "latest.pt"
PHASE3A_MULTIWAIT = REPO_ROOT / "checkpoints_phase3a" / "v5_multiwait" / "latest.pt"
PHASE3B_SEARCH = REPO_ROOT / "checkpoints_phase3b" / "v5_mw_search_fork25" / "latest.pt"

V5_POOL_SEEDS: List[Tuple[str, Path]] = [
    ("v5_wait1.pt", PHASE3A_WAIT1),
    ("v5_multiwait.pt", PHASE3A_MULTIWAIT),
    ("v5_3b_search.pt", PHASE3B_SEARCH),
]

# 6 strong V4 rushers/champions (ZERO baked_W!)
V4_SPARRING_SEEDS: List[Tuple[str, Path]] = [
    ("v4_macro_v1.pt", REPO_ROOT / "checkpoints_macro_v1" / "v4_macro_v1" / "spatial_latest.pt"),
    ("exp_macro.pt", REPO_ROOT / "checkpoints_macro_v1" / "exploiter_vs_macro_v1" / "spatial_latest.pt"),
    ("c2_a_lam095.pt", REPO_ROOT / "checkpoints_phase2_c2" / "c2_a_lam095" / "spatial_latest.pt"),
    ("c3_t256_fork25.pt", REPO_ROOT / "checkpoints_phase2_c3" / "c3_t256_fork25" / "spatial_latest.pt"),
    ("c3_post_e1_self_t256.pt", REPO_ROOT / "checkpoints_phase2_c3" / "c3_post_e1_self_t256" / "spatial_latest.pt"),
    ("c3_post_e2_cross_t256.pt", REPO_ROOT / "checkpoints_phase2_c3" / "c3_post_e2_cross_t256" / "spatial_latest.pt"),
]

# Eval V4 Champions (includes exp_macro + benchmark-only baked_W)
# Tuple: (name, rel_path, phase3b_ref_pct, allow_legacy_hash_mismatch)
V4_EVAL_BENCHMARKS: List[Tuple[str, str, Optional[float], bool]] = [
    ("v4_macro_v1", "checkpoints_macro_v1/v4_macro_v1/spatial_latest.pt", 7.25, True),
    ("exp_macro", "checkpoints_macro_v1/exploiter_vs_macro_v1/spatial_latest.pt", None, True),
    ("c2_a_lam095", "checkpoints_phase2_c2/c2_a_lam095/spatial_latest.pt", 1.62, True),
    ("c3_t256_fork25", "checkpoints_phase2_c3/c3_t256_fork25/spatial_latest.pt", 0.75, True),
    ("baked_W (bench)", "checkpoints_step0/v4_bc_weighted_baked.pt", 87.25, True),
]

EVAL_SEEDS: List[int] = list(range(100501, 100701))  # 200 fresh unused matched seeds
SEND_INDICES = {i for i, nm in enumerate(V4_ACTION_NAMES) if nm.startswith("Send")}


def _prepare_isolated_pools(v5_pool_dir: Path, v4_pool_dir: Path) -> Tuple[List[str], List[str]]:
    if v5_pool_dir.exists():
        shutil.rmtree(v5_pool_dir)
    if v4_pool_dir.exists():
        shutil.rmtree(v4_pool_dir)
    v5_pool_dir.mkdir(parents=True, exist_ok=True)
    v4_pool_dir.mkdir(parents=True, exist_ok=True)

    v5_seeded: List[str] = []
    for dst_name, src_path in V5_POOL_SEEDS:
        if not src_path.exists():
            raise FileNotFoundError(f"Missing V5 pool checkpoint: {src_path}")
        shutil.copy2(src_path, v5_pool_dir / dst_name)
        v5_seeded.append(dst_name)

    v4_seeded: List[str] = []
    for dst_name, src_path in V4_SPARRING_SEEDS:
        if "baked" in dst_name.lower() or "baked" in str(src_path).lower():
            raise RuntimeError(f"Hard rule violation: baked_W forbidden in training pool ({src_path})")
        if not src_path.exists():
            raise FileNotFoundError(f"Missing V4 sparring checkpoint: {src_path}")
        shutil.copy2(src_path, v4_pool_dir / dst_name)
        v4_seeded.append(dst_name)

    return v5_seeded, v4_seeded


def _summarize_v5_train_metrics(
    save_dir: Path,
    log_file: Path,
    measured_wall_s: float = 0.0,
    v5_seeded: Optional[List[str]] = None,
    v4_seeded: Optional[List[str]] = None,
) -> Dict[str, Any]:
    metrics_jsonl = save_dir / "train_metrics.jsonl"
    rows = [json.loads(ln) for ln in metrics_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    ckpt = torch.load(save_dir / "latest.pt", map_location="cpu", weights_only=False)
    last = rows[-1] if rows else {}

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
        "last_v4_pfsp": last.get("v4_pfsp", {}),
        "search_calls": int(search_calls),
        "search_mean_q_spread": round(float(np.mean(search_q_spreads)), 4) if search_q_spreads else 0.0,
        "search_mean_s": round(float(np.mean(search_times)), 3) if search_times else 0.0,
        "search_total_s": round(float(np.sum(search_times)), 1) if search_times else 0.0,
        "v5_pool_seeded": v5_seeded or [x[0] for x in V5_POOL_SEEDS],
        "v4_pool_seeded": v4_seeded or [x[0] for x in V4_SPARRING_SEEDS],
        "sim_hash": str(ckpt.get("sim_hash", "")),
    }


def _run_phase3c_training(
    save_dir: Path,
    v5_pool_dir: Path,
    v4_pool_dir: Path,
    log_file: Path,
    updates: int,
    max_wall_seconds: float,
    num_envs: int,
    rollout_steps: int,
    v4_league_frac: float,
    v4_pfsp_ema_alpha: float,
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

    v5_seeded, v4_seeded = _prepare_isolated_pools(v5_pool_dir, v4_pool_dir)

    cmd = [
        sys.executable,
        str(REPO_ROOT / "rl" / "train_v5.py"),
        "--spatial-arch", "oracle_ptr",
        "--init-ckpt", str(PHASE3B_SEARCH),
        "--save-dir", str(save_dir),
        "--league-dir", str(v5_pool_dir),
        "--log-jsonl", str(metrics_jsonl),
        "--log-file", str(log_file),
        "--run-name", "phase3c_v5_3c_sparring",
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
        "--v4-league-dir", str(v4_pool_dir),
        "--v4-league-frac", f"{v4_league_frac:.4f}",
        "--v4-allow-hash-mismatch",
        "--v4-pfsp-ema-alpha", f"{v4_pfsp_ema_alpha:.6f}",
        "--ent-coef", "0.0025",
        "--ent-coef-end", "0.0004",
        "--sub-ent-mult", "0.05",
        "--lr", "2.5e-4",
        "--lr-end", "3e-5",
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
        f"\n[PHASE 3C TRAIN] Starting v5_3c_sparring (updates={updates}, wall_cap={max_wall_seconds:.0f}s, "
        f"v4_frac={v4_league_frac}, v5_pool={v5_seeded}, v4_pool={v4_seeded})...",
        flush=True,
    )
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), check=False)
    wall_s = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Phase 3C training failed with return code {proc.returncode}")

    return _summarize_v5_train_metrics(save_dir, log_file, wall_s, v5_seeded, v4_seeded)


def train_fresh_v4_exploiter_vs_v5(
    target_v5_ckpt: Path,
    init_v4_ckpt: Path,
    save_dir: Path,
    log_file: Path,
    num_envs: int = 512,
    rollout_steps: int = 128,
    updates: int = 650,
    seed: int = 10301,
) -> Dict[str, Any]:
    """
    Trains a fresh V4 SpatialDFAGruPolicy PPO exploiter (`separate_gru + bce`, `sim2real=True`)
    as P0 against frozen V5 `v5_3c_sparring` as P1 via `step_mixed_v4_v5_into_bf16`.
    """
    t_start = time.perf_counter()
    save_dir.mkdir(parents=True, exist_ok=True)
    log_file.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_cuda else torch.float32
    if use_cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if use_cuda:
        torch.cuda.manual_seed_all(seed)

    sim_hash_val = str(btdb_env.sim_hash("data", ["data/maps/offside.toml"]))
    assert sim_hash_val in ACCEPTED_SIM_HASHES

    with open(log_file, "w", encoding="utf-8") as lfh:
        def _log(msg: str) -> None:
            print(msg, flush=True)
            lfh.write(msg + "\n")
            lfh.flush()

        model, ck_init = load_spatial_model(
            str(init_v4_ckpt),
            device,
            critic_arch="separate_gru",
            vf_loss="bce",
            expected_sim_hash=sim_hash_val,
            allow_hash_mismatch=False,
            for_training=True,
        )
        if not bool(ck_init.get("sim2real", False)):
            raise ValueError(f"Exploiter init ckpt {init_v4_ckpt} must have sim2real=True")

        v5_opp, ck_v5 = load_v5_model(
            str(target_v5_ckpt),
            device,
            expected_sim_hash=sim_hash_val,
            allow_hash_mismatch=False,
        )
        v5_wait1_only = bool(ck_v5.get("wait1_only", False))
        v5_opp = v5_opp.to(device=device, dtype=amp_dtype).eval()
        for p_param in v5_opp.parameters():
            p_param.requires_grad_(False)
        if use_cuda:
            v5_opp.gru.flatten_parameters()

        N = int(num_envs)
        T = int(rollout_steps)
        U = int(updates)
        lr_start, lr_end = 2e-4, 3e-5
        critic_lr_start = 5e-4
        critic_lr_end = critic_lr_start * (lr_end / lr_start)
        ent_start, ent_end = 0.004, 0.0005
        sp_ent_start, sp_ent_end = 0.00012, 0.000015
        gamma, gae_lambda = 1.0, 0.95
        clip_coef, vf_coef, max_grad_norm, target_kl = 0.15, 0.5, 0.5, 0.02
        ppo_epochs, warmup_updates = 2, 15

        _log(
            f"[EXP-V4-VS-V5] started_utc={_dt.datetime.now(_dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')} "
            f"| init={init_v4_ckpt.name} | target={target_v5_ckpt.name} (wait1_only={v5_wait1_only}) "
            f"| N={N} T={T} U={U} seed={seed} sim_hash={sim_hash_val[:12]}"
        )

        env = btdb_env.VecOffsideEnv(
            "data", N, FRAME_SKIP, MAX_TICKS_R1, 0, 0.0, False,
            ["data/maps/offside.toml"], 0, True, False,
            (seed * 1000003 + 1) & 0xFFFFFFFFFFFFFFFF,
        )
        env.set_disable_reserve(True)
        env.set_wait1_only(v5_wait1_only)

        sp_table = torch.from_numpy(env.map_spatial_table()).to(device)
        sp_table_inf = sp_table.to(amp_dtype)
        cf_np, cxy_np = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
        with torch.no_grad():
            v5_oracle_keys = v5_opp.encode_oracle_static_keys(torch.from_numpy(cf_np).to(device, dtype=amp_dtype))
            v5_cand_xy_g = torch.from_numpy(cxy_np).to(device, dtype=torch.float32)

        bm64 = _make_v4_bm64(device)
        bm24 = _make_bit_masks_24(device)
        bm16 = _make_bit_masks_16(device)
        v4_s2r_inf = build_v4_sim2real_mask(model.obs_dim, device, amp_dtype)
        v4_s2r_f32 = build_v4_sim2real_mask(model.obs_dim, device, torch.float32)
        v5_s2r_inf = build_v5_sim2real_mask(V5_OBS_DIM, device, amp_dtype)

        pol_inf = SpatialDFAGruPolicy(
            model.obs_dim, model.num_types, model.hidden, model.gru_dim,
            model.ptr_dim, model.spatial_feat_dim, critic_arch=model.critic_arch, vf_loss=model.vf_loss,
        ).to(device, dtype=amp_dtype).eval()
        _sync_v4_bf16_copy(model, pol_inf, flatten=True)

        actor_named = [(n, p) for n, p in model.named_parameters() if not _is_critic_param(n)]
        critic_named = [(n, p) for n, p in model.named_parameters() if _is_critic_param(n)]
        actor_params = [p for _, p in actor_named if p.requires_grad]
        critic_params = [p for _, p in critic_named if p.requires_grad]
        opt_actor = torch.optim.AdamW(_make_adamw_param_groups(actor_named, lr_start, 1e-4), lr=lr_start, eps=1e-5, fused=use_cuda)
        opt_critic = torch.optim.AdamW(_make_adamw_param_groups(critic_named, critic_lr_start, 1e-4), lr=critic_lr_start, eps=1e-5, fused=use_cuda)

        pin = use_cuda
        obs0 = np.empty((N, V5_OBS_DIM), dtype=np.uint16)
        tm0_v5 = np.empty((N, V5_NUM_TYPES), dtype=np.bool_)
        pm0_v5 = np.empty((N, V5_NUM_PTR_TYPES), dtype=np.uint32)
        obs1 = np.empty((N, V5_OBS_DIM), dtype=np.uint16)
        tm1_v5 = np.empty((N, V5_NUM_TYPES), dtype=np.bool_)
        pm1_v5 = np.empty((N, V5_NUM_PTR_TYPES), dtype=np.uint32)
        cand0 = np.empty((N, 3, 2), dtype=np.uint64)
        cand1 = np.empty((N, 3, 2), dtype=np.uint64)
        mids = np.empty((N,), dtype=np.int64)
        rew_np = np.empty((N,), dtype=np.float32)
        done_np = np.empty((N,), dtype=np.float32)
        rnd_np = np.empty((N,), dtype=np.int32)
        win_np = np.empty((N,), dtype=np.int32)
        aw0 = np.ones((N,), dtype=np.uint8)
        aw1 = np.ones((N,), dtype=np.uint8)

        h_v4_tm0 = torch.empty((N, SPATIAL_NUM_TYPES), dtype=torch.bool, pin_memory=pin)
        np_v4_tm0 = h_v4_tm0.numpy()
        h_o0_v4 = torch.empty((N, V4_OBS_DIM), dtype=torch.uint16, pin_memory=pin)
        np_o0_v4 = h_o0_v4.numpy()
        h_mids = torch.empty((N,), dtype=torch.int64, pin_memory=pin)
        np_mids = h_mids.numpy()
        h_at0 = torch.empty((N,), dtype=torch.int64, pin_memory=pin)
        np_at0 = h_at0.numpy()
        ac0_np = np.zeros((N,), dtype=np.int64)
        af0_np = np.zeros((N,), dtype=np.int64)
        c_bits_scratch = np.empty((N, SPATIAL_WORDS), dtype=np.int64)
        f_bits_scratch = np.empty((N,), dtype=np.int64)

        buf_obs = torch.empty((T, N, V4_OBS_DIM), dtype=torch.bfloat16, device=device)
        buf_tmask = torch.empty((T, N, SPATIAL_NUM_TYPES), dtype=torch.bool, device=device)
        buf_cbits = torch.zeros((T, N, SPATIAL_WORDS), dtype=torch.int64, device=device)
        buf_fbits = torch.zeros((T, N), dtype=torch.int64, device=device)
        buf_mids = torch.empty((T, N), dtype=torch.int64, device=device)
        buf_at = torch.empty((T, N), dtype=torch.int64, device=device)
        buf_ac = torch.zeros((T, N), dtype=torch.int64, device=device)
        buf_af = torch.zeros((T, N), dtype=torch.int64, device=device)
        buf_logp = torch.empty((T, N), dtype=torch.float32, device=device)
        buf_logp_c = torch.zeros((T, N), dtype=torch.float32, device=device)
        buf_logp_f = torch.zeros((T, N), dtype=torch.float32, device=device)
        buf_val = torch.empty((T, N), dtype=torch.float32, device=device)
        buf_rew_cpu = torch.empty((T, N), dtype=torch.float32, pin_memory=pin)
        buf_done_t_cpu = torch.empty((T, N), dtype=torch.float32, pin_memory=pin)
        np_buf_rew = buf_rew_cpu.numpy()
        np_buf_done_t = buf_done_t_cpu.numpy()
        buf_rew = torch.empty((T, N), dtype=torch.float32, device=device)
        buf_done_t = torch.empty((T, N), dtype=torch.float32, device=device)
        buf_done_cpu = np.zeros((T, N), dtype=np.bool_)
        buf_is_place_cpu = np.zeros((T, N), dtype=np.bool_)

        n_mbs = 8
        mb_envs = N // n_mbs
        flat_src = np.empty((T * mb_envs,), dtype=np.int64)
        bs_arr = np.empty((T,), dtype=np.int64)
        isrc_arr = np.empty((mb_envs,), dtype=np.int64)
        idst_arr = np.empty((mb_envs,), dtype=np.int64)

        env.reset_v5_into_bf16(
            obs0, tm0_v5, pm0_v5, place_mode="oracle_ptr", cand_bits_p0=cand0,
            obs_p1=obs1, type_mask_p1=tm1_v5, ptr_mask_p1=pm1_v5, cand_bits_p1=cand1, map_ids=mids,
        )
        h = pol_inf.init_hidden(N, device, dtype=amp_dtype)
        hc = pol_inf.init_critic_hidden(N, device, dtype=amp_dtype)
        assert hc is not None
        h_v5 = v5_opp.init_hidden(N, device, dtype=amp_dtype)
        prev_done = np.zeros((N,), dtype=np.bool_)
        ev_at_ready = torch.cuda.Event() if use_cuda else None

        ep_wins = ep_draws = ep_losses = 0
        ep_rnd_sum = 0.0
        tot_w = tot_d = tot_l = 0
        ckpt_out_path = str(save_dir / "spatial_latest.pt")

        for upd in range(1, U + 1):
            upd_rel = upd - 1
            critic_only_now = upd_rel < warmup_updates
            actor_total = max(1, U - warmup_updates)
            actor_prog = 0.0 if critic_only_now else min(1.0, (upd_rel - warmup_updates) / max(actor_total - 1, 1))
            lr_mult = 0.5 * (1.0 + math.cos(math.pi * actor_prog))
            cur_lr = lr_end + (lr_start - lr_end) * lr_mult
            cur_critic_lr = critic_lr_start if critic_only_now else (critic_lr_end + (critic_lr_start - critic_lr_end) * lr_mult)
            cur_ent = ent_start + (ent_end - ent_start) * actor_prog
            cur_sp_ent = sp_ent_start + (sp_ent_end - sp_ent_start) * actor_prog

            h0_init = h.detach().clone()
            hc0_init = hc.detach().clone()
            with torch.no_grad():
                k_table_inf = pol_inf.encode_coarse_table(sp_table_inf)

            buf_ac.zero_()
            buf_af.zero_()
            buf_fbits.zero_()
            buf_logp_c.zero_()
            buf_logp_f.zero_()
            buf_is_place_cpu.fill(False)

            with torch.no_grad():
                for t in range(T):
                    np.copyto(np_o0_v4, v5_obs_to_v4_obs(obs0))
                    env.get_spatial_type_masks_into(0, np_v4_tm0)
                    np.copyto(np_mids, mids)

                    o0_priv = h_o0_v4.view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=use_cuda)
                    tm0_g = h_v4_tm0.to(device, non_blocking=use_cuda)
                    mi_g = h_mids.to(device, non_blocking=use_cuda)
                    o0_act = apply_v4_sim2real(o0_priv, v4_s2r_inf)

                    t_logits, h_out, h = pol_inf.forward_trunk_step_actor_only(o0_act, h)
                    raw_val, hc = pol_inf.forward_critic_step(o0_priv, hc)
                    val_p = pol_inf.value_from_raw(raw_val)
                    a_type, lp_t, _ = _masked_log_softmax_and_sample(t_logits, tm0_g, greedy=False)
                    h_at0.copy_(a_type, non_blocking=use_cuda)
                    if ev_at_ready is not None:
                        ev_at_ready.record(torch.cuda.current_stream())

                    buf_obs[t].copy_(o0_priv)
                    buf_tmask[t].copy_(tm0_g)
                    buf_mids[t].copy_(mi_g)
                    buf_at[t].copy_(a_type)
                    buf_logp[t].copy_(lp_t)
                    buf_val[t].copy_(val_p.float())
                    buf_done_cpu[t] = prev_done

                    # Frozen V5 P1 opponent forward (with Multi-Wait GRU freeze!)
                    o1_priv = torch.from_numpy(obs1).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=use_cuda)
                    tm1_g = torch.from_numpy(tm1_v5).to(device, non_blocking=use_cuda)
                    if v5_wait1_only:
                        tm1_g[:, 1:3] = False
                    pm1_g = torch.from_numpy(pm1_v5.view(np.int32)).to(device, non_blocking=use_cuda)
                    pb1_g = torch.from_numpy(cand1.view(np.int64)).to(device, non_blocking=use_cuda)
                    aw1_b = aw1 > 0
                    aw1_g = torch.from_numpy(aw1_b).to(device, non_blocking=use_cuda)

                    out_v5 = act_v5_batch(
                        model=v5_opp, env=env, player_idx=1, env_indices_np=None,
                        obs_actor_gpu=apply_v5_sim2real(o1_priv, v5_s2r_inf), obs_priv_gpu=None,
                        tmask_gpu=tm1_g, pmask_gpu=pm1_g, place_bits_gpu=pb1_g, map_ids_gpu=mi_g,
                        awake_mask_gpu=aw1_g, awake_mask_cpu=aw1_b, h=h_v5, hc=None,
                        bit_masks_64=bm64, bit_masks_24=bm24, bit_masks_16=bm16,
                        oracle_static_keys=v5_oracle_keys, oracle_cand_xy=v5_cand_xy_g,
                        greedy=False, compute_logp=False, amp_dtype=amp_dtype,
                    )
                    h_v5 = out_v5["h"]

                    if ev_at_ready is not None:
                        ev_at_ready.synchronize()

                    ac0_np.fill(0)
                    af0_np.fill(0)
                    p0_loc = np.flatnonzero((np_at0 >= 1) & (np_at0 <= 3))
                    k0 = int(p0_loc.size)
                    if k0 > 0:
                        slots_np = (np_at0[p0_loc] - 1).astype(np.int64, copy=False)
                        env.get_spatial_coarse_bits_into(0, p0_loc, slots_np, c_bits_scratch[:k0])
                        p_idx_g = torch.from_numpy(p0_loc).to(device, non_blocking=use_cuda)
                        slots_g = torch.from_numpy(slots_np).to(device, non_blocking=use_cuda)
                        cb_g = torch.from_numpy(c_bits_scratch[:k0]).to(device, non_blocking=use_cuda)
                        h_p = h_out.index_select(0, p_idx_g)
                        mids_p = mi_g.index_select(0, p_idx_g)
                        c_mask = unpack_u64_bits_1200(cb_g, bm64)
                        c_logits = pol_inf.coarse_logits_for_placements(h_p, slots_g, mids_p, k_table_inf)
                        c_act, lp_c, _ = _masked_log_softmax_and_sample(c_logits, c_mask, greedy=False)
                        c_act_np = c_act.cpu().numpy()

                        env.get_spatial_fine_bits_into(0, p0_loc, slots_np, c_act_np, f_bits_scratch[:k0])
                        fb_g = torch.from_numpy(f_bits_scratch[:k0]).to(device, non_blocking=use_cuda)
                        f_mask = unpack_u64_bits_64(fb_g, bm64)
                        f_logits = pol_inf.fine_logits_for_placements(h_p, slots_g, mids_p, c_act, k_table_inf)
                        f_act, lp_f, _ = _masked_log_softmax_and_sample(f_logits, f_mask, greedy=False)
                        f_act_np = f_act.cpu().numpy()

                        ac0_np[p0_loc] = c_act_np
                        af0_np[p0_loc] = f_act_np
                        buf_ac[t].index_copy_(0, p_idx_g, c_act)
                        buf_af[t].index_copy_(0, p_idx_g, f_act)
                        buf_cbits[t].index_copy_(0, p_idx_g, cb_g)
                        buf_fbits[t].index_copy_(0, p_idx_g, fb_g)
                        fb_valid = (fb_g != 0).float()
                        buf_logp_c[t].index_copy_(0, p_idx_g, lp_c * fb_valid)
                        buf_logp_f[t].index_copy_(0, p_idx_g, lp_f * fb_valid)
                        buf_is_place_cpu[t, p0_loc] = (f_bits_scratch[:k0] != 0)

                    if use_cuda:
                        torch.cuda.current_stream().synchronize()
                    env.step_mixed_v4_v5_into_bf16(
                        False, True,
                        np_at0, ac0_np, af0_np,
                        out_v5["at_np"], out_v5["arg1_np"], out_v5["arg2_np"],
                        obs0, tm0_v5, pm0_v5, obs1, tm1_v5, pm1_v5,
                        rew_np, done_np, rnd_np, win_np, aw0, aw1,
                        place_mode="oracle_ptr", cand_bits_p0=cand0, cand_bits_p1=cand1, map_ids=mids,
                    )

                    np_buf_rew[t] = rew_np
                    np_buf_done_t[t] = done_np
                    d_b = done_np > 0.5
                    prev_done = d_b
                    if d_b.any():
                        for idx_d in np.flatnonzero(d_b):
                            ep_rnd_sum += float(rnd_np[idx_d])
                            w = int(win_np[idx_d])
                            if w > 0:
                                ep_wins += 1; tot_w += 1
                            elif w < 0:
                                ep_losses += 1; tot_l += 1
                            else:
                                ep_draws += 1; tot_d += 1
                        d_g = torch.from_numpy(d_b).to(device)
                        h[:, d_g, :] = 0.0
                        hc[:, d_g, :] = 0.0
                        h_v5[:, d_g, :] = 0.0

                buf_rew.copy_(buf_rew_cpu, non_blocking=use_cuda)
                buf_done_t.copy_(buf_done_t_cpu, non_blocking=use_cuda)
                np.copyto(np_o0_v4, v5_obs_to_v4_obs(obs0))
                o_boot = h_o0_v4.view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=use_cuda)
                nv_raw, _ = pol_inf.forward_critic_step(o_boot, hc)
                next_val = pol_inf.value_from_raw(nv_raw).float()
                ret, adv = _compute_gae_bce_jit(buf_rew, buf_done_t, buf_val, next_val, gamma, gae_lambda)

            for pg in opt_actor.param_groups:
                pg["lr"] = cur_lr
            for pg in opt_critic.param_groups:
                pg["lr"] = cur_critic_lr

            obs_flat = buf_obs.view(-1, V4_OBS_DIM)
            tm_flat = buf_tmask.view(-1, SPATIAL_NUM_TYPES)
            at_flat = buf_at.view(-1)
            ac_flat = buf_ac.view(-1)
            af_flat = buf_af.view(-1)
            cb_flat = buf_cbits.view(-1, SPATIAL_WORDS)
            fb_flat = buf_fbits.view(-1)
            mi_flat = buf_mids.view(-1)
            lp_flat = buf_logp.view(-1)
            lpc_flat = buf_logp_c.view(-1)
            lpf_flat = buf_logp_f.view(-1)
            adv_flat = adv.view(-1)
            ret_flat = ret.view(-1)
            is_place_flat = buf_is_place_cpu.reshape(-1)

            model.train()
            pg_acc = vf_acc = ent_t_acc = kl_acc = 0.0
            n_mb_ran = 0
            stop_kl = False

            for ep in range(ppo_epochs):
                if stop_kl:
                    break
                perm = np.random.permutation(N)
                ep_kl_sum = 0.0
                for mb in range(n_mbs):
                    mb_idx = perm[mb * mb_envs : (mb + 1) * mb_envs].astype(np.int64)
                    n_seg, n_init, max_len = btdb_env.build_packed_gru_plan_into(
                        buf_done_cpu, mb_idx, flat_src, bs_arr, isrc_arr, idst_arr
                    )
                    f_idx = torch.from_numpy(flat_src).to(device, non_blocking=use_cuda)
                    bs_cpu = torch.from_numpy(bs_arr[:max_len].copy())
                    isrc_t = torch.from_numpy(isrc_arr[:n_init]).to(device, non_blocking=use_cuda) if n_init > 0 else None
                    idst_t = torch.from_numpy(idst_arr[:n_init]).to(device, non_blocking=use_cuda) if n_init > 0 else None
                    p_idx_np = np.flatnonzero(is_place_flat[flat_src])
                    n_place = int(p_idx_np.size)
                    p_idx = torch.from_numpy(p_idx_np).to(device, non_blocking=use_cuda) if n_place > 0 else None

                    obs_p_priv = obs_flat.index_select(0, f_idx)
                    ret_p = ret_flat.index_select(0, f_idx)

                    if critic_only_now:
                        opt_critic.zero_grad(set_to_none=True)
                        hc_in = torch.zeros((1, n_seg, model.gru_dim), dtype=amp_dtype, device=device)
                        if n_init > 0 and isrc_t is not None and idst_t is not None:
                            hc_in[0].index_copy_(0, idst_t, hc0_init[0].index_select(0, isrc_t))
                        raw_val = (
                            model.forward_critic_packed_bf16(obs_p_priv, bs_cpu, hc_in)
                            if use_cuda else model.forward_critic_packed(obs_p_priv.float(), bs_cpu, hc_in.float())
                        )
                        vf_loss = F.binary_cross_entropy_with_logits(raw_val.float(), ret_p.clamp(0.0, 1.0))
                        (vf_coef * vf_loss).backward()
                        torch.nn.utils.clip_grad_norm_(critic_params, max_grad_norm)
                        opt_critic.step()
                        vf_acc += float(vf_loss.item())
                        n_mb_ran += 1
                        continue

                    h_in = torch.zeros((1, n_seg, model.gru_dim), dtype=amp_dtype, device=device)
                    if n_init > 0 and isrc_t is not None and idst_t is not None:
                        h_in[0].index_copy_(0, idst_t, h0_init[0].index_select(0, isrc_t))
                    obs_p_act = (
                        apply_v4_sim2real(obs_p_priv, v4_s2r_inf)
                        if use_cuda else apply_v4_sim2real(obs_p_priv.float(), v4_s2r_f32)
                    )
                    tm_p = tm_flat.index_select(0, f_idx)
                    at_p = at_flat.index_select(0, f_idx)
                    old_lp_p = lp_flat.index_select(0, f_idx)
                    adv_p = adv_flat.index_select(0, f_idx)

                    opt_actor.zero_grad(set_to_none=True)
                    opt_critic.zero_grad(set_to_none=True)
                    t_logits, _, h_out = (
                        model.forward_trunk_packed_bf16(obs_p_act, bs_cpu, h_in)
                        if use_cuda else model.forward_trunk_packed(obs_p_act, bs_cpu, h_in.float())
                    )
                    new_lp_t, ent_t = _masked_logp_and_ent(t_logits, tm_p, at_p)
                    log_r_t = (new_lp_t - old_lp_p).clamp(-20.0, 20.0)
                    r_t = log_r_t.exp()
                    pg_type = torch.maximum(-adv_p * r_t, -adv_p * r_t.clamp(1.0 - clip_coef, 1.0 + clip_coef)).mean()
                    approx_kl = ((r_t - 1.0) - log_r_t).mean()

                    if n_place > 0 and p_idx is not None:
                        f_place = f_idx.index_select(0, p_idx)
                        ac_s = ac_flat.index_select(0, f_place)
                        af_s = af_flat.index_select(0, f_place)
                        cb_s = cb_flat.index_select(0, f_place)
                        fb_s = fb_flat.index_select(0, f_place)
                        mids_s = mi_flat.index_select(0, f_place)
                        old_lpc_s = lpc_flat.index_select(0, f_place)
                        old_lpf_s = lpf_flat.index_select(0, f_place)
                        adv_sp = adv_p.index_select(0, p_idx)
                        slots = at_p.index_select(0, p_idx) - 1

                        oh_s = F.one_hot(slots.clamp(0, 2), num_classes=3).float()
                        cnt_s = oh_s.sum(dim=0)
                        adv_mean_s = (adv_sp.unsqueeze(1) * oh_s).sum(dim=0) / cnt_s.clamp_min(1.0)
                        adv_sp_c = adv_sp - (adv_mean_s * (cnt_s >= 2.0).float())[slots.clamp(0, 2)]

                        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                            k_tab = model.encode_coarse_table(sp_table)
                            h_p = h_out.index_select(0, p_idx)
                            c_logits = model.coarse_logits_for_placements(h_p, slots, mids_s, k_tab)
                            f_logits = model.fine_logits_for_placements(h_p, slots, mids_s, ac_s, k_tab)
                        lp_c, ent_c = _masked_logp_and_ent(c_logits, unpack_u64_bits_1200(cb_s, bm64), ac_s)
                        lp_f, ent_f = _masked_logp_and_ent(f_logits, unpack_u64_bits_64(fb_s, bm64), af_s)
                        rc = (lp_c - old_lpc_s).clamp(-20.0, 20.0).exp()
                        rf = (lp_f - old_lpf_s).clamp(-20.0, 20.0).exp()
                        pg_c = torch.maximum(-adv_sp_c * rc, -adv_sp_c * rc.clamp(1.0 - clip_coef, 1.0 + clip_coef)).mean()
                        pg_f = torch.maximum(-adv_sp_c * rf, -adv_sp_c * rf.clamp(1.0 - clip_coef, 1.0 + clip_coef)).mean()
                        pg_loss = pg_type + 0.06 * pg_c + 0.04 * pg_f
                        ent_c_mean, ent_f_mean = ent_c.mean(), ent_f.mean()
                    else:
                        pg_loss = pg_type
                        ent_c_mean = torch.zeros((), device=device)
                        ent_f_mean = torch.zeros((), device=device)

                    hc_in = torch.zeros((1, n_seg, model.gru_dim), dtype=amp_dtype, device=device)
                    if n_init > 0 and isrc_t is not None and idst_t is not None:
                        hc_in[0].index_copy_(0, idst_t, hc0_init[0].index_select(0, isrc_t))
                    raw_val = (
                        model.forward_critic_packed_bf16(obs_p_priv, bs_cpu, hc_in)
                        if use_cuda else model.forward_critic_packed(obs_p_priv.float(), bs_cpu, hc_in.float())
                    )
                    vf_loss = F.binary_cross_entropy_with_logits(raw_val.float(), ret_p.clamp(0.0, 1.0))
                    ent_t_mean = ent_t.mean()
                    actor_loss = pg_loss - cur_ent * ent_t_mean - cur_sp_ent * (ent_c_mean + 0.5 * ent_f_mean)
                    (actor_loss + vf_coef * vf_loss).backward()
                    torch.nn.utils.clip_grad_norm_(actor_params, max_grad_norm)
                    torch.nn.utils.clip_grad_norm_(critic_params, max_grad_norm)
                    opt_actor.step()
                    opt_critic.step()

                    kl_v = float(approx_kl.item())
                    pg_acc += float(pg_loss.item())
                    vf_acc += float(vf_loss.item())
                    ent_t_acc += float(ent_t_mean.item())
                    kl_acc += kl_v
                    ep_kl_sum += kl_v
                    n_mb_ran += 1
                    if kl_v > 1.5 * target_kl:
                        stop_kl = True
                        break
                if (ep + 1) < ppo_epochs and (not critic_only_now) and (ep_kl_sum / max(n_mbs, 1)) > target_kl:
                    stop_kl = True
                    break

            _sync_v4_bf16_copy(model, pol_inf, flatten=False)

            if (upd == 1) or (upd % 25 == 0) or (upd == warmup_updates) or (upd == U):
                el = time.perf_counter() - t_start
                ep_tot = ep_wins + ep_draws + ep_losses
                wr_pct = 100.0 * (ep_wins + 0.5 * ep_draws) / max(ep_tot, 1)
                avg_r = ep_rnd_sum / max(ep_tot, 1)
                d = max(n_mb_ran, 1)
                tag = "WARMUP" if critic_only_now else "PPO   "
                _log(
                    f"[EXP U {upd:3d}/{U}] [{tag}] el={el:6.1f}s | ep={ep_tot:4d} ({ep_wins}-{ep_draws}-{ep_losses}) "
                    f"ExpWR={wr_pct:5.1f}% avgR={avg_r:4.1f} | pg={pg_acc/d:+.4f} vf={vf_acc/d:.4f} "
                    f"kl={kl_acc/d:.4f} entT={ent_t_acc/d:.3f} lr={cur_lr:.2e}"
                )
                ep_wins = ep_draws = ep_losses = 0
                ep_rnd_sum = 0.0

            if (upd % 100 == 0) or (upd == U):
                save_spatial_checkpoint(
                    ckpt_out_path, model, opt_actor, upd,
                    extra={
                        "tag": "exp_v4_vs_v5_3c",
                        "sim2real": True,
                        "seed": seed,
                        "init_ckpt": str(init_v4_ckpt.relative_to(REPO_ROOT)).replace("\\", "/"),
                        "target_v5_ckpt": str(target_v5_ckpt.relative_to(REPO_ROOT)).replace("\\", "/"),
                        "num_envs": N,
                        "rollout_steps": T,
                    },
                    optimizer_critic=opt_critic,
                    sim_hash=sim_hash_val,
                )

        wall_s = time.perf_counter() - t_start
        _log(
            f"[EXP-V4-VS-V5 DONE] updates={U} wall={wall_s:.1f}s | "
            f"cum_W-D-L={tot_w}-{tot_d}-{tot_l} | saved={ckpt_out_path}"
        )

    return {
        "ckpt_path": str((save_dir / "spatial_latest.pt").relative_to(REPO_ROOT)).replace("\\", "/"),
        "init_ckpt": str(init_v4_ckpt.relative_to(REPO_ROOT)).replace("\\", "/"),
        "target_v5_ckpt": str(target_v5_ckpt.relative_to(REPO_ROOT)).replace("\\", "/"),
        "updates": int(updates),
        "num_envs": int(num_envs),
        "rollout_steps": int(rollout_steps),
        "seed": int(seed),
        "wall_s": round(wall_s, 2),
        "train_cum_wdl": f"{tot_w}-{tot_d}-{tot_l}",
    }


def eval_v5_vs_v4_exploiter_detailed(
    v5_model: Any,
    wait1_only: bool,
    v4_exp_model: Any,
    seeds: List[int],
    device: torch.device,
    amp_dtype: torch.dtype,
    v5_s2r_mask: torch.Tensor,
    v4_s2r_mask: torch.Tensor,
    boot_seed: int,
) -> Dict[str, Any]:
    """
    Mirrored 2xlen(seeds) eval of V5 vs V4 exploiter returning full V5 metrics PLUS
    honest G1 exploiter score, terminal round histogram, and top bloon sends by exploiter.
    """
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
    exp_send_counts: Counter = Counter()
    exp_win_rounds: List[int] = []
    v5_win_rounds: List[int] = []

    for half_idx, v5_is_p0 in enumerate((True, False)):
        torch.manual_seed(seeds[0] + 30013 * (half_idx + 1))
        env = btdb_env.VecOffsideEnv(
            "data", B, FRAME_SKIP, MAX_TICKS_R1, 0, 0.0, False,
            ["data/maps/offside.toml"], 0, True, False, seeds[0],
        )
        env.set_disable_reserve(True)
        env.set_wait1_only(wait1_only)

        with torch.no_grad():
            sp_tab = torch.from_numpy(env.map_spatial_table()).to(device, dtype=amp_dtype)
            v4_k_tab = v4_exp_model.encode_coarse_table(sp_tab)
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

        env.reset_v5_into_bf16(
            obs0_np, tm0_np, pm0_np, place_mode="oracle_ptr", cand_bits_p0=cand0_np,
            obs_p1=obs1_np, type_mask_p1=tm1_np, ptr_mask_p1=pm1_np, cand_bits_p1=cand1_np, map_ids=mids_np,
        )
        env.reseed_env_opponents(seeds)

        h_v5 = v5_model.init_hidden(B, device, dtype=amp_dtype)
        h_v4 = v4_exp_model.init_hidden(B, device, dtype=amp_dtype)
        finished = np.zeros(B, dtype=bool)
        max_r_arr = np.ones(B, dtype=np.int32)
        counters = {k: np.zeros(B, dtype=np.int32) for k in STAT_KEYS}
        hw = hd = hl = 0
        v5_pi = 0 if v5_is_p0 else 1
        v4_pi = 1 if v5_is_p0 else 0
        max_steps = (MAX_TICKS_R1 // FRAME_SKIP) + 64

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
                    v4_exp_model, env, v4_pi, None, o_v4_act, v4_tm_g, None, mi_g,
                    v4_k_tab, h_v4, bm64, greedy=False, amp_dtype=amp_dtype,
                )

                # Track active exploiter bloon sends
                for act_i in at4[~finished]:
                    ai = int(act_i)
                    if ai in SEND_INDICES:
                        exp_send_counts[V4_ACTION_NAMES[ai]] += 1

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
                            v5_win_rounds.append(tr)
                        elif v5_wc < 0:
                            v4_wins += 1; hl += 1; per_seed_seat[half_idx, i] = 0.0
                            exp_win_rounds.append(tr)
                        else:
                            draws += 1; hd += 1; per_seed_seat[half_idx, i] = 0.5
                        for k in STAT_KEYS:
                            game_stats[k].append(float(counters[k][i]))
                    dg = torch.from_numpy(d_mask).to(device)
                    h_v5[:, dg, :] = 0.0
                    h_v4[:, dg, :] = 0.0
                if finished.all():
                    break
        assert finished.all(), f"Not all exploiter games finished within {max_steps} steps"
        seat_scores_pct.append(round(100.0 * (hw + 0.5 * hd) / max(hw + hd + hl, 1), 2))

    paired_scores = 0.5 * (per_seed_seat[0] + per_seed_seat[1])
    res = _summarize_cell(
        v5_wins, draws, v4_wins, paired_scores, term_rounds_all, max_rounds_all,
        game_stats, action_hist, total_awake, boot_seed,
    )
    res["as_p0_pct"] = seat_scores_pct[0]
    res["as_p1_pct"] = seat_scores_pct[1]

    # Exploitability view (Exp vs V5 = 1 - V5 score)
    res["exploiter_wdl"] = f"{v4_wins}-{draws}-{v5_wins}"
    res["exploiter_score_pct"] = round(100.0 - res["score_pct"], 2)
    res["exploiter_ci_lo_pct"] = round(100.0 - res["ci_hi_pct"], 2)
    res["exploiter_ci_hi_pct"] = round(100.0 - res["ci_lo_pct"], 2)

    # Terminal round histogram
    buckets = [
        ("R1-10", 1, 10),
        ("R11", 11, 11),
        ("R12", 12, 12),
        ("R13", 13, 13),
        ("R14-15", 14, 15),
        ("R16-19", 16, 19),
        ("R20-24", 20, 24),
        ("R25+", 25, 999),
    ]
    n_tot = max(len(term_rounds_all), 1)
    r_hist: Dict[str, Dict[str, Any]] = {}
    for bname, lo, hi in buckets:
        cnt_all = sum(1 for r in term_rounds_all if lo <= r <= hi)
        cnt_exp_w = sum(1 for r in exp_win_rounds if lo <= r <= hi)
        cnt_v5_w = sum(1 for r in v5_win_rounds if lo <= r <= hi)
        r_hist[bname] = {
            "total": cnt_all,
            "pct": round(100.0 * cnt_all / n_tot, 2),
            "exp_wins": cnt_exp_w,
            "v5_wins": cnt_v5_w,
        }
    res["round_histogram"] = r_hist
    res["exploiter_top_sends"] = [
        {"send": nm, "total": int(cnt), "per_game": round(cnt / n_tot, 2)}
        for nm, cnt in exp_send_counts.most_common(10)
    ]
    return res


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Phase 3C: V5 Multi-Wait + Search + Forks + V4 Sparring League")
    p.add_argument("--updates", type=int, default=1000)
    p.add_argument("--max-wall-seconds", type=float, default=3000.0)
    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--rollout-steps", type=int, default=128)
    p.add_argument("--v4-league-frac", type=float, default=0.375)
    p.add_argument("--v4-pfsp-ema-alpha", type=float, default=0.005)
    p.add_argument("--search-every", type=int, default=0)
    p.add_argument("--search-roots", type=int, default=16)
    p.add_argument("--search-k", type=int, default=8)
    p.add_argument("--search-r", type=int, default=2)
    p.add_argument("--search-h", type=int, default=64)
    p.add_argument("--search-distill-steps", type=int, default=2)
    p.add_argument("--seed", type=int, default=7501)
    p.add_argument("--exp-num-envs", type=int, default=512)
    p.add_argument("--exp-rollout-steps", type=int, default=128)
    p.add_argument("--exp-updates", type=int, default=650)
    p.add_argument("--exp-seed", type=int, default=10301)
    p.add_argument("--skip-train", action="store_true")
    p.add_argument("--skip-exploiter", action="store_true")
    p.add_argument("--out-dir", default="logs/phase3c_v5_v4_sparring")
    args = p.parse_args(argv)

    sim_hash = str(btdb_env.sim_hash("data", ["data/maps/offside.toml"]))
    assert sim_hash in ACCEPTED_SIM_HASHES, f"Unexpected sim_hash: {sim_hash} not in {sorted(ACCEPTED_SIM_HASHES)}"
    assert str(btdb_env.SIM_PHYSICS_VERSION) in ACCEPTED_PHYSICS_VERSIONS

    ckpt_root = REPO_ROOT / "checkpoints_phase3c"
    v5_ckpt_dir = ckpt_root / "v5_3c_sparring"
    v5_pool_dir = ckpt_root / "v5_pool"
    v4_pool_dir = ckpt_root / "v4_sparring_pool"
    exp_dir = ckpt_root / "exp_v4_vs_v5_3c"

    out_dir = REPO_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    train_log = out_dir / "train_v5_3c.log"
    exp_log = out_dir / "train_exp_v4_vs_v5_3c.log"

    # Stage 1: Main V5 Phase 3C Training
    if args.skip_train:
        train_meta = _summarize_v5_train_metrics(v5_ckpt_dir, train_log)
    else:
        train_meta = _run_phase3c_training(
            save_dir=v5_ckpt_dir,
            v5_pool_dir=v5_pool_dir,
            v4_pool_dir=v4_pool_dir,
            log_file=train_log,
            updates=args.updates,
            max_wall_seconds=args.max_wall_seconds,
            num_envs=args.num_envs,
            rollout_steps=args.rollout_steps,
            v4_league_frac=args.v4_league_frac,
            v4_pfsp_ema_alpha=args.v4_pfsp_ema_alpha,
            search_every=args.search_every,
            search_roots=args.search_roots,
            search_k=args.search_k,
            search_r=args.search_r,
            search_h=args.search_h,
            search_distill_steps=args.search_distill_steps,
            seed=args.seed,
        )

    v5_latest_path = v5_ckpt_dir / "latest.pt"
    exp_init_path = REPO_ROOT / "checkpoints_phase2_c3" / "c3_t256_fork25" / "spatial_latest.pt"

    # Stage 2: Fresh 650-Update V4 Exploiter Probe vs Frozen v5_3c_sparring
    if args.skip_exploiter and (exp_dir / "spatial_latest.pt").exists():
        exp_ck = torch.load(exp_dir / "spatial_latest.pt", map_location="cpu", weights_only=False)
        exp_train_meta = {
            "ckpt_path": str((exp_dir / "spatial_latest.pt").relative_to(REPO_ROOT)).replace("\\", "/"),
            "init_ckpt": str(exp_init_path.relative_to(REPO_ROOT)).replace("\\", "/"),
            "target_v5_ckpt": str(v5_latest_path.relative_to(REPO_ROOT)).replace("\\", "/"),
            "updates": int(exp_ck.get("update", args.exp_updates)),
            "num_envs": int(args.exp_num_envs),
            "rollout_steps": int(args.exp_rollout_steps),
            "seed": int(args.exp_seed),
            "wall_s": 0.0,
            "train_cum_wdl": "skipped",
        }
    else:
        exp_train_meta = train_fresh_v4_exploiter_vs_v5(
            target_v5_ckpt=v5_latest_path,
            init_v4_ckpt=exp_init_path,
            save_dir=exp_dir,
            log_file=exp_log,
            num_envs=args.exp_num_envs,
            rollout_steps=args.exp_rollout_steps,
            updates=args.exp_updates,
            seed=args.exp_seed,
        )

    # Stage 3: Comprehensive Evaluation (200 fresh unused seeds 100501..100700)
    print(
        "\n[PHASE 3C EVAL] Loading models for 200-seed evaluation (100501..100700, native T=1.0, sim2real=True)...",
        flush=True,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    v5_s2r = build_v5_sim2real_mask(V5_OBS_DIM, device, amp_dtype)
    v4_s2r = build_v4_sim2real_mask(V4_OBS_DIM, device, amp_dtype)

    m_3c, _ = load_v5_model(str(v5_latest_path), device, expected_sim_hash=sim_hash)
    m_3c = m_3c.to(device=device, dtype=amp_dtype).eval()
    m_3b, _ = load_v5_model(str(PHASE3B_SEARCH), device, expected_sim_hash=sim_hash)
    m_3b = m_3b.to(device=device, dtype=amp_dtype).eval()
    m_mw, _ = load_v5_model(str(PHASE3A_MULTIWAIT), device, expected_sim_hash=sim_hash)
    m_mw = m_mw.to(device=device, dtype=amp_dtype).eval()
    if device.type == "cuda":
        m_3c.gru.flatten_parameters()
        m_3b.gru.flatten_parameters()
        m_mw.gru.flatten_parameters()

    t_eval0 = time.perf_counter()
    bseed = 20263500

    # 1. Cross-Arch H2H vs Mature V4 Champions (400 mirrored games/cell)
    print("\n[EVAL 1/5] Cross-Arch H2H vs V4 Champions (200 seeds x 2 seats = 400 mirrored games/cell)...", flush=True)
    v4_results: Dict[str, Dict[str, Any]] = {}
    v4_models_cache: Dict[str, Any] = {}
    for v4_name, v4_rel, p3b_ref, v4_allow_legacy in V4_EVAL_BENCHMARKS:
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
        res = eval_v5_vs_v4_mirrored(m_3c, False, v4_m, EVAL_SEEDS, device, amp_dtype, v5_s2r, v4_s2r, boot_seed=bseed)
        if p3b_ref is not None:
            res["phase3b_ref_pct"] = p3b_ref
            res["delta_vs_3b_pp"] = round(res["score_pct"] - p3b_ref, 2)
        v4_results[v4_name] = res
        d_str = f" (vs 3B: {res['delta_vs_3b_pp']:+.2f}pp)" if p3b_ref is not None else ""
        print(
            f"  -> 3C vs {v4_name:16s}: {res['wdl']:10s} ({res['score_pct']:5.2f}% "
            f"[{res['ci_lo_pct']:4.1f}%, {res['ci_hi_pct']:4.1f}%]{d_str} | P0={res['as_p0_pct']:.1f}% P1={res['as_p1_pct']:.1f}%) | "
            f"UpgFP1={res['upg_farm_p1']:.2f} 20+={res['max_20_plus']:.2f} 30+={res['max_30_plus']:.2f} "
            f"SMFC={res['smfc_acts']:.2f} GZ={res['gz_acts']:.2f} AvgR={res['avg_r']:.2f} "
            f"W={res['wait1_pct']:.0f}/{res['wait4_pct']:.0f}/{res['wait12_pct']:.0f}%",
            flush=True,
        )
    bseed += 1
    pooled_v4 = _pool_cells_paired(list(v4_results.values()), boot_seed=bseed)
    bseed += 1
    pooled_v4_no_baked = _pool_cells_paired(
        [v4_results[k] for k in ("v4_macro_v1", "exp_macro", "c2_a_lam095", "c3_t256_fork25")],
        boot_seed=bseed,
    )
    print(
        f"  => Pooled vs 4 Mature V4 (ex-baked_W, 1600g): {pooled_v4_no_baked['wdl']} ({pooled_v4_no_baked['score_pct']:.2f}% "
        f"[{pooled_v4_no_baked['ci_lo_pct']:.1f}%, {pooled_v4_no_baked['ci_hi_pct']:.1f}%])",
        flush=True,
    )
    print(
        f"  => Pooled vs All 5 V4 (2000g): {pooled_v4['wdl']} ({pooled_v4['score_pct']:.2f}% "
        f"[{pooled_v4['ci_lo_pct']:.1f}%, {pooled_v4['ci_hi_pct']:.1f}%])",
        flush=True,
    )

    # 2. 10-Bot Gauntlet (200 games/bot = 2,000 games)
    print("\n[EVAL 2/5] 10-Bot Gauntlet (200 fresh seeds/bot = 2,000 games)...", flush=True)
    bot_results: Dict[str, Dict[str, Any]] = {}
    for bot_name in DEFAULT_BOT_POOL:
        _, bot_mode = BOT_MODE_REGISTRY[bot_name.lower()]
        bseed += 1
        res = eval_v5_vs_bot_seeded(m_3c, False, bot_mode, EVAL_SEEDS, device, amp_dtype, v5_s2r, boot_seed=bseed)
        bot_results[bot_name] = res
        print(
            f"  -> 3C vs {bot_name:12s}: {res['wdl']:10s} ({res['score_pct']:5.2f}% "
            f"[{res['ci_lo_pct']:4.1f}%, {res['ci_hi_pct']:4.1f}%]) | "
            f"AvgR={res['avg_r']:.2f} W={res['wait1_pct']:.0f}/{res['wait4_pct']:.0f}/{res['wait12_pct']:.0f}%",
            flush=True,
        )
    bseed += 1
    pooled_bots = _pool_cells_paired(list(bot_results.values()), boot_seed=bseed)
    print(
        f"  => Pooled 10-Bot (2000g): {pooled_bots['wdl']} ({pooled_bots['score_pct']:.2f}% "
        f"[{pooled_bots['ci_lo_pct']:.1f}%, {pooled_bots['ci_hi_pct']:.1f}%], vs 3B 94.78%: {pooled_bots['score_pct'] - 94.78:+.2f}pp)",
        flush=True,
    )

    # 3. V5 Progression H2H (400 mirrored games/cell)
    print("\n[EVAL 3/5] V5 Progression H2H (200 seeds x 2 seats = 400 mirrored games/cell)...", flush=True)
    v5_h2h_results: Dict[str, Dict[str, Any]] = {}
    for opp_name, opp_m in (("v5_3b_search", m_3b), ("v5_multiwait", m_mw)):
        bseed += 1
        res = eval_v5_vs_v5_mirrored(m_3c, False, opp_m, False, EVAL_SEEDS, device, amp_dtype, v5_s2r, boot_seed=bseed)
        v5_h2h_results[opp_name] = res
        print(
            f"  -> 3C vs {opp_name:14s}: {res['wdl']:10s} ({res['score_pct']:5.2f}% "
            f"[{res['ci_lo_pct']:4.1f}%, {res['ci_hi_pct']:4.1f}%] | P0={res['as_p0_pct']:.1f}% P1={res['as_p1_pct']:.1f}%) | "
            f"AvgR={res['avg_r']:.2f} R20+={res['r20_pct']:.1f}%",
            flush=True,
        )

    # 4. Held-Out Zero-Leakage R16-R28 Fork Eval (400 mirrored games/cell)
    print("\n[EVAL 4/5] Held-Out Episode-Split R16-R28 Fork Eval (200 stratified base snaps x 2 seats = 400 games/cell)...", flush=True)
    fork_snaps, fork_info = _select_stratified_eval_fork_snaps(EVAL_FORK_ARCHIVE, n_total=len(EVAL_SEEDS), seed=EVAL_SEEDS[0])
    fork_results: Dict[str, Dict[str, Any]] = {}

    bseed += 1
    res_fk_3b = eval_v5_vs_v5_mirrored(
        m_3c, False, m_3b, False, EVAL_SEEDS, device, amp_dtype, v5_s2r,
        boot_seed=bseed, max_ticks=MAX_TICKS_FORK, fork_snaps=fork_snaps,
    )
    fork_results["v5_3b_search"] = res_fk_3b
    print(
        f"  -> 3C vs v5_3b_search [FORK]: {res_fk_3b['wdl']:10s} ({res_fk_3b['score_pct']:5.2f}% "
        f"[{res_fk_3b['ci_lo_pct']:4.1f}%, {res_fk_3b['ci_hi_pct']:4.1f}%] | P0={res_fk_3b['as_p0_pct']:.1f}% P1={res_fk_3b['as_p1_pct']:.1f}%) | "
        f"AvgR={res_fk_3b['avg_r']:.2f} R20+={res_fk_3b['r20_pct']:.1f}% R25+={res_fk_3b['r25_pct']:.1f}%",
        flush=True,
    )

    bseed += 1
    res_fk_c3 = eval_v5_vs_v4_mirrored(
        m_3c, False, v4_models_cache["c3_t256_fork25"], EVAL_SEEDS, device, amp_dtype, v5_s2r, v4_s2r,
        boot_seed=bseed, max_ticks=MAX_TICKS_FORK, fork_snaps=fork_snaps,
    )
    res_fk_c3["phase3b_ref_pct"] = 33.00
    res_fk_c3["delta_vs_3b_pp"] = round(res_fk_c3["score_pct"] - 33.00, 2)
    fork_results["c3_t256_fork25"] = res_fk_c3
    print(
        f"  -> 3C vs c3_t256_fork25 [FORK]: {res_fk_c3['wdl']:10s} ({res_fk_c3['score_pct']:5.2f}% "
        f"[{res_fk_c3['ci_lo_pct']:4.1f}%, {res_fk_c3['ci_hi_pct']:4.1f}%] | vs 3B: {res_fk_c3['delta_vs_3b_pp']:+.2f}pp | "
        f"P0={res_fk_c3['as_p0_pct']:.1f}% P1={res_fk_c3['as_p1_pct']:.1f}%) | "
        f"AvgR={res_fk_c3['avg_r']:.2f} R20+={res_fk_c3['r20_pct']:.1f}% R25+={res_fk_c3['r25_pct']:.1f}%",
        flush=True,
    )

    # 5. Fresh G1 Exploitability Probe (v5_3c vs exp_v4_vs_v5_3c, 400 mirrored games)
    print("\n[EVAL 5/5] Fresh G1 Exploitability Probe (v5_3c vs exp_v4_vs_v5_3c, 400 mirrored games)...", flush=True)
    m_exp, _ = load_spatial_model(str(exp_dir / "spatial_latest.pt"), device, expected_sim_hash=sim_hash, allow_hash_mismatch=False)
    m_exp = m_exp.to(device=device, dtype=amp_dtype).eval()
    if device.type == "cuda":
        m_exp.gru.flatten_parameters()
    bseed += 1
    exp_eval = eval_v5_vs_v4_exploiter_detailed(
        m_3c, False, m_exp, EVAL_SEEDS, device, amp_dtype, v5_s2r, v4_s2r, boot_seed=bseed
    )
    print(
        f"  -> 3C vs exp_v4_vs_v5_3c: V5={exp_eval['wdl']} ({exp_eval['score_pct']:5.2f}% "
        f"[{exp_eval['ci_lo_pct']:4.1f}%, {exp_eval['ci_hi_pct']:4.1f}%]) | "
        f"Exp={exp_eval['exploiter_wdl']} ({exp_eval['exploiter_score_pct']:5.2f}% "
        f"[{exp_eval['exploiter_ci_lo_pct']:4.1f}%, {exp_eval['exploiter_ci_hi_pct']:4.1f}%]) | "
        f"P0={exp_eval['as_p0_pct']:.1f}% P1={exp_eval['as_p1_pct']:.1f}% AvgR={exp_eval['avg_r']:.2f}",
        flush=True,
    )
    print(f"     Round histogram: {exp_eval['round_histogram']}", flush=True)
    print(f"     Exploiter top sends: {exp_eval['exploiter_top_sends'][:6]}", flush=True)

    eval_wall_s = time.perf_counter() - t_eval0

    report = {
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sim_hash": sim_hash,
        "sim_physics_version": str(btdb_env.SIM_PHYSICS_VERSION),
        "eval_seeds": [EVAL_SEEDS[0], EVAL_SEEDS[-1]],
        "bootstrap_resamples": BOOT_RESAMPLES,
        "eval_wall_s": round(eval_wall_s, 2),
        "training": train_meta,
        "exploiter_training": exp_train_meta,
        "v4_champions": _strip_internal(v4_results),
        "v4_pooled_ex_baked": pooled_v4_no_baked,
        "v4_pooled_all5": pooled_v4,
        "bots_10": _strip_internal(bot_results),
        "bots_pooled": pooled_bots,
        "v5_progression_h2h": _strip_internal(v5_h2h_results),
        "heldout_fork_info": fork_info,
        "heldout_fork_h2h": _strip_internal(fork_results),
        "g1_exploitability": _strip_internal(exp_eval),
    }

    hdr = "| Matchup | W-D-L | (W+0.5D)/N [95% Boot CI] | UpgFP1/g | Max 2-0+/g | Max 3-0+/g | SMFC/g | GZ/g | AvgR | R20+% | R25+% | Wait(1/4/12)% |"
    sep = "| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |"
    wp = train_meta["last_wait_pct"]

    md: List[str] = [
        "# Phase 3C: V5 Semi-MDP (`Multi-Wait`) + Inline Gumbel CRN Search + 25% `v2026.4` Forks + Mature V4 Sparring Scorecard",
        "",
        f"- **Timestamp (UTC):** `{report['timestamp_utc']}` | **Eval Wall:** `{eval_wall_s:.1f}s`",
        f"- **Provenance:** `sim_hash={sim_hash}` | `version={btdb_env.SIM_PHYSICS_VERSION}`",
        f"- **Training Config:** init from `checkpoints_phase3b/v5_mw_search_fork25/latest.pt`, `oracle_ptr`, `Multi-Wait (1/4/12)`, `disable_reserve=True`, `sim2real=True`, `shaping=0.0`, `gamma=1.0`, `gae_lambda=0.995`, `lr=2.5e-4->3e-5` (cosine), `ent=0.0025->0.0004`, `sub_ent=0.05`, `N=1024` (`N_v5=640` `mode=23` + `N_v4=384` `mode=0` mixed V4 sparring), `v4_pfsp_ema_alpha={args.v4_pfsp_ema_alpha}`, `fork_prob=0.25` (`offside_v2026_4_r16_28_train.btdbarch`, burnin=`8`), inline Gumbel CRN search `every={args.search_every}, H={args.search_h}`.",
        f"- **Pools (Zero `baked_W` in training):** V5 pool `{train_meta['v5_pool_seeded']}` (`cycle_updates=250`, `pfsp=hard`); Frozen V4 sparring pool `{train_meta['v4_pool_seeded']}`.",
        f"- **Eval Protocol:** `200` fresh unused matched seeds (`100501..100700`), native `T=1.0`, `sim2real=True`, paired-by-seed bootstrap 95% CIs (`{BOOT_RESAMPLES}` resamples).",
        "",
        "## Training Summary",
        "",
        "| Model | Updates | Wall (s) | Env Game Ticks | Awake Decisions | Mean Horizon (s) | Mean dt/dec | Search Calls (mean s / Q_spread) | Final Wait(1/4/12)% |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |",
        f"| `v5_3c_sparring` | {train_meta['updates']} | {train_meta['wall_s']:.1f} | "
        f"{train_meta['total_env_game_ticks']:,} | {train_meta['total_awake_decisions']:,} | "
        f"**{train_meta['mean_rollout_game_s']:.1f}s** (last {train_meta['last_rollout_game_s']:.1f}s) | "
        f"{train_meta['mean_dt']:.2f} | {train_meta['search_calls']} ({train_meta['search_mean_s']:.2f}s / {train_meta['search_mean_q_spread']:.4f}) | "
        f"{wp[0]:.1f}/{wp[1]:.1f}/{wp[2]:.1f}% |",
        "",
    ]

    if train_meta.get("last_v4_pfsp"):
        md.extend([
            "### Final Training V4-PFSP Sparring Stats",
            "",
            "| V4 Opponent | Sparring Games | Final EMA WR% | Cum WR% | Final PFSP Weight% |",
            "| :--- | ---: | ---: | ---: | ---: |",
        ])
        for nm, st in train_meta["last_v4_pfsp"].items():
            md.append(f"| `{nm}` | {st['games']:,} | {st['ema_wr_pct']:.2f}% | {st['cum_wr_pct']:.2f}% | {st['prob_pct']:.1f}% |")
        md.append("")

    md.extend([
        "## 1. Cross-Architecture H2H vs. Mature V4 Champions (`400` Mirrored Games/Cell, R1-Start)",
        "",
        hdr, sep,
    ])
    for v4_name, _, p3b_ref, _ in V4_EVAL_BENCHMARKS:
        c = v4_results[v4_name]
        ref_tag = f" [3B={p3b_ref:.2f}%, {c['delta_vs_3b_pp']:+.2f}pp]" if p3b_ref is not None else ""
        md.append(_fmt_cell_row(f"`v5_3c` vs `{v4_name}` (P0={c['as_p0_pct']:.1f}%, P1={c['as_p1_pct']:.1f}%){ref_tag}", c))
    md.append(_fmt_cell_row("**`v5_3c` Pooled vs 4 Mature V4 (ex-`baked_W`, 1600g)**", pooled_v4_no_baked))
    md.append(_fmt_cell_row("**`v5_3c` Pooled vs All 5 V4 (2000g)**", pooled_v4))

    md.extend([
        "",
        "## 2. 10-Bot Gauntlet (`200` Fresh Seeds/Bot = `2,000` Games)",
        "",
        hdr, sep,
    ])
    for bot_name in DEFAULT_BOT_POOL:
        md.append(_fmt_cell_row(f"`v5_3c` vs `{bot_name}`", bot_results[bot_name]))
    md.append(_fmt_cell_row(f"**`v5_3c` Pooled 10-Bot (2000g) [3B=94.78%, {pooled_bots['score_pct'] - 94.78:+.2f}pp]**", pooled_bots))

    md.extend([
        "",
        "## 3. V5 Progression H2H (`400` Mirrored Games/Cell, R1-Start)",
        "",
        hdr, sep,
    ])
    for opp_name in ("v5_3b_search", "v5_multiwait"):
        c = v5_h2h_results[opp_name]
        md.append(_fmt_cell_row(f"`v5_3c` vs `{opp_name}` (P0={c['as_p0_pct']:.1f}%, P1={c['as_p1_pct']:.1f}%)", c))

    md.extend([
        "",
        f"## 4. Held-Out Episode-Split `R16-R28` Fork Eval (`{fork_info['eval_archive']}`, `400` Mirrored Games/Cell)",
        "",
        f"- **Strata:** `{fork_info['selected_strata']}` | **Unique Held-Out Episodes:** `{fork_info['selected_unique_episodes']}` | `max_ticks={MAX_TICKS_FORK}`",
        "",
        hdr, sep,
    ])
    for fk_opp in ("v5_3b_search", "c3_t256_fork25"):
        c = fork_results[fk_opp]
        ref_tag = f" [3B=33.00%, {c['delta_vs_3b_pp']:+.2f}pp]" if fk_opp == "c3_t256_fork25" else ""
        md.append(_fmt_cell_row(f"`v5_3c` vs `{fk_opp}` [FORK] (P0={c['as_p0_pct']:.1f}%, P1={c['as_p1_pct']:.1f}%){ref_tag}", c))

    md.extend([
        "",
        "## 5. Fresh `G1` Exploitability Probe (`exp_v4_vs_v5_3c`, `400` Mirrored Games, R1-Start)",
        "",
        f"- **Exploiter Training:** `{exp_train_meta['updates']}` updates (`N={exp_train_meta['num_envs']}, T={exp_train_meta['rollout_steps']}`, seed=`{exp_train_meta['seed']}`, wall=`{exp_train_meta['wall_s']:.1f}s`), initialized from `{exp_train_meta['init_ckpt']}`, trained strictly against frozen `v5_3c_sparring` via `step_mixed_v4_v5_into_bf16`.",
        f"- **Honest `G1` Score (V5 `v5_3c` vs `exp_v4_vs_v5_3c`):** `{exp_eval['wdl']}` = **{exp_eval['score_pct']:.2f}%** [{exp_eval['ci_lo_pct']:.1f}%, {exp_eval['ci_hi_pct']:.1f}%] (P0={exp_eval['as_p0_pct']:.1f}%, P1={exp_eval['as_p1_pct']:.1f}%).",
        f"- **Exploiter Score (`exp_v4_vs_v5_3c` vs `v5_3c`):** `{exp_eval['exploiter_wdl']}` = **{exp_eval['exploiter_score_pct']:.2f}%** [{exp_eval['exploiter_ci_lo_pct']:.1f}%, {exp_eval['exploiter_ci_hi_pct']:.1f}%].",
        "",
        hdr, sep,
        _fmt_cell_row(f"`v5_3c` vs `exp_v4_vs_v5_3c` (P0={exp_eval['as_p0_pct']:.1f}%, P1={exp_eval['as_p1_pct']:.1f}%)", exp_eval),
        "",
        "### Terminal Round Histogram (`v5_3c` vs `exp_v4_vs_v5_3c`, `400` Games)",
        "",
        "| Round Bucket | Games | % of Games | `exp_v4` Wins | `v5_3c` Wins |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ])
    for bname, binfo in exp_eval["round_histogram"].items():
        md.append(f"| {bname} | {binfo['total']} | {binfo['pct']:.1f}% | {binfo['exp_wins']} | {binfo['v5_wins']} |")

    md.extend([
        "",
        "### Top Exploiter Bloon Sends (`exp_v4_vs_v5_3c`, `400` Games)",
        "",
        "| Send Action | Total Sends | Sends / Game |",
        "| :--- | ---: | ---: |",
    ])
    for srow in exp_eval["exploiter_top_sends"]:
        md.append(f"| `{srow['send']}` | {srow['total']:,} | {srow['per_game']:.2f} |")

    (out_dir / "scorecard.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (out_dir / "scorecard.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[PHASE 3C DONE] Saved {out_dir / 'scorecard.md'} and {out_dir / 'scorecard.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
