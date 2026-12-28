"""
Offside-Only Stage-3 Farming Mastery GPU Campaign Orchestrator (`scripts/run_offside_farm_stage3.py`).

100% Offside-Only (`data/maps/offside.toml`, `map_summary_dim=48`, `--sim2real`, `--shaping 0.0`,
`--search-every 0`, `--wait1-only`, `--disable-reserve`), fully resumable via `.done_*.json`
markers under `logs/offside_farm_s3/` and cached 400g mirrored Offside H2H payoffs.

Stages:
  - 3.1       : Class-Weighted Fork-Rich DAgger v3 (`v5_farm_seed_v3.pt`, mode=33, 300u,
                nonwait_weight=3.0, macro_verb_weight=8.0, label_smooth=0.005 wait-only,
                fork_prob=0.45 on sim_hash-matched R18-R28 BRF+ZOMG archive) + immediate
                `--tier seed`, `--tier fast`, and M5d Stress Probe (100g vs DfaRef mode=26).
  - 3.2a      : Intermediate Macro-Foundation Anchor (`farm_s3_macro_foundation`, 800u, T=256,
                mode=33, KLA 0.045->0.015@U800 maxR=14 nonwait_mult=8.0, 11-member balanced
                Nash PFSP) + probes at U200/U400/U600/U800 (`--tier fast` + 100g exp_farm2_cross
                + 100g M5d) + BEST_FOUNDATION_CKPT selection.
  - 3.2b_m1   : Stage-3 Wave-A Main 1 `farm_s3_macro` (1200u, T=256, mode=34, KLA 0.035->0@U700
                maxR=14 nonwait_mult=6.0, 500u strict pure-RL tail, 15-member Farming-Anchored
                Blended Dual Nash PFSP with exp_r17a_cross <= 0.15) + probes at U200/U400/U700/U950/U1200.
  - 3.2b_m2   : Stage-3 Wave-A Main 2 `farm_s3_combat` (1100u, T=256, mode=30, KLA 0.030->0@U600
                maxR=12 nonwait_mult=6.0, 500u strict pure-RL tail, 15-member Farming-Anchored
                Blended Dual Nash PFSP) + probes at U200/U400/U600/U850/U1100.
  - 3.3_audit : Official frozen 20-gate `--tier full` audits on `farm_s3_macro` (u1200) and
                `farm_s3_combat` (u1100) (+ KLA=0 boundary audit if >20% Max 2-0+ tail drift),
                M5d 200g Stress Audits vs DfaRef (mode=26) & Grandmaster (mode=21), 400g H2H vs
                S2 members & each other, and 17x17 Offside Exact LP.
  - 3.3_m6    : M6 Fresh 85.2M (650u @ T=256, N=512) Dual-Basin Exploiters (`exp_farm3_self`,
                `exp_farm3_cross`) targeting ONLY symmetric Nash over `{farm_s3_macro, farm_s3_combat}`,
                400g mirrored evals vs all 17 + each other, exact mixture exploitability, and
                19x19 Offside Exact LP.
  - 3.3_waveb : Conditional Wave-B Counter-Farm Main `farm_s3_wB` (1000u, T=256, mode=30,
                KLA 0.028->0@U500 maxR=12 nonwait_mult=6.0, 500u strict pure-RL tail, 19-member
                Farming-Only Dual Nash PFSP) if max(M6 vs S3 Wave-A Nash) > 55% OR best S3
                Wave-A main < 18/20 Tier-1 PASS; probes + full audit + M5d 200g + 20x20 Exact LP.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import btdb_env
from rl.nash_psro import (
    PayoffMatrixCache,
    check_exploiter_hygiene,
    evaluate_exploiter_vs_nash_mixture,
    export_v5_payoff_json,
    project_bounded_simplex,
    sha256_file,
    solve_capped_anchored_train_meta,
    solve_restricted_minimax_deploy,
    solve_symmetric_nash,
)
from rl.train_v5 import (
    SPATIAL_WORDS,
    V5_MASK_VERSION,
    V5_NUM_PTR_TYPES,
    V5_NUM_TYPES,
    V5_OBS_DIM,
    _make_bit_masks_16,
    _make_bit_masks_24,
    _make_bit_masks_64,
    apply_sim2real_obs_mask as apply_v5_sim2real,
    build_sim2real_obs_mask,
)
from scripts.eval_offside_farm_suite import (
    BatchFarmTracker,
    GameTelemetryStore,
    V5PolicyRunner,
    load_v5_policy,
    summarize_telemetry,
)
from scripts.eval_r14_multimap_suite import (
    paired_bootstrap_ci,
    select_stratified_fork_snaps,
    summarize_wdl_scores,
)
from scripts.eval_v5_scoreboard import (
    _load_v5_for_eval,
    evaluate_v5_h2h_pair,
)


# =============================================================================
# Constants & Canonical Paths
# =============================================================================

PY_EXE = sys.executable
EXPECTED_SIM_HASH = "1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7"
DATA_DIR = "data"
OFFSIDE_MAP = "data/maps/offside.toml"
FORK_ARCHIVE_TRAIN = "data/fork_archives/offside_v2026_5_r18_28_brf_gz_train.btdbarch"
FORK_ARCHIVE_EVAL = "data/fork_archives/offside_v2026_5_r18_28_brf_gz_eval.btdbarch"
V4_SPARRING_DIR = "checkpoints_v5_nash_psro_r8/v4_sparring_pool"

R17_WAVE_B_DIR = REPO_ROOT / "checkpoints_r17_gen8" / "wave_b_league"
S2_CKPT_ROOT = REPO_ROOT / "checkpoints_offside_farm_s2"
S2_LOG_ROOT = REPO_ROOT / "logs" / "offside_farm_s2"
S2_PAYOFF_CACHE = S2_LOG_ROOT / "payoff_cache.json"
S2_PAYOFF_15X15_LP = S2_LOG_ROOT / "payoff_15x15_lp.json"

CKPT_ROOT = REPO_ROOT / "checkpoints_offside_farm_s3"
LOG_ROOT = REPO_ROOT / "logs" / "offside_farm_s3"
PAIR_EVAL_DIR = LOG_ROOT / "pair_evals"
M5D_EVAL_DIR = LOG_ROOT / "m5d_evals"
PROBE_H2H_DIR = LOG_ROOT / "probe_h2h"
PAYOFF_CACHE_PATH = LOG_ROOT / "payoff_cache.json"

SEED_V3_CKPT = CKPT_ROOT / "v5_farm_seed_v3.pt"
LEAGUE_FOUNDATION_DIR = CKPT_ROOT / "league_foundation"
LEAGUE_S3_WAVE_A_DIR = CKPT_ROOT / "league_s3_wave_a"
M6_TARGET_LEAGUE_DIR = CKPT_ROOT / "m6_target_league"
LEAGUE_S3_WAVE_B_DIR = CKPT_ROOT / "league_s3_wave_b"

FOUNDATION_SAVE_DIR = CKPT_ROOT / "farm_s3_macro_foundation"
MACRO_SAVE_DIR = CKPT_ROOT / "farm_s3_macro"
COMBAT_SAVE_DIR = CKPT_ROOT / "farm_s3_combat"
WB_SAVE_DIR = CKPT_ROOT / "farm_s3_wB"

H2H_GAMES = 400
H2H_SEED_START = 110001
H2H_SEED_END = 110200
H2H_BATCH_SIZE = 256
H2H_FRAME_SKIP = 6
H2H_MAX_TICKS = 20000

BOT_MODE_DFA_REF = 26
BOT_MODE_GRANDMASTER = 21

# Exact 10 M4 Gauntlet members
M4_MEMBERS: List[Dict[str, str]] = [
    {"name": "exp_r17a_self",     "role": "exploiter", "src": str(R17_WAVE_B_DIR / "exp_r17a_self.pt")},
    {"name": "exp_r17a_cross",    "role": "exploiter", "src": str(R17_WAVE_B_DIR / "exp_r17a_cross.pt")},
    {"name": "r17_s4_jugg_macro", "role": "main",      "src": str(R17_WAVE_B_DIR / "r17_s4_jugg_macro.pt")},
    {"name": "r17_s2_jugg_def",   "role": "main",      "src": str(R17_WAVE_B_DIR / "r17_s2_jugg_def.pt")},
    {"name": "r17_s1_gen",        "role": "main",      "src": str(R17_WAVE_B_DIR / "r17_s1_gen.pt")},
    {"name": "r17_s3_tempo_jugg", "role": "main",      "src": str(R17_WAVE_B_DIR / "r17_s3_tempo_jugg.pt")},
    {"name": "exp_r16_self",      "role": "exploiter", "src": str(R17_WAVE_B_DIR / "exp_r16_self.pt")},
    {"name": "r16_s6_counter_b",  "role": "main",      "src": str(R17_WAVE_B_DIR / "r16_s6_counter_b.pt")},
    {"name": "r16_s1_gen",        "role": "main",      "src": str(R17_WAVE_B_DIR / "r16_s1_gen.pt")},
    {"name": "r14_s2_jugg",       "role": "main",      "src": str(R17_WAVE_B_DIR / "r14_s2_jugg.pt")},
]

# Exact 5 Stage-2 additions (completing the 15-member S2 population)
S2_EXTRA_MEMBERS: List[Dict[str, str]] = [
    {"name": "farm_s1_macro",   "role": "main",      "src": str(S2_CKPT_ROOT / "farm_s1_macro" / "ckpt_u1200.pt")},
    {"name": "farm_s2_combat",  "role": "main",      "src": str(S2_CKPT_ROOT / "farm_s2_combat" / "ckpt_u1000.pt")},
    {"name": "exp_farm2_self",  "role": "exploiter", "src": str(S2_CKPT_ROOT / "exp_farm2_self" / "latest.pt")},
    {"name": "exp_farm2_cross", "role": "exploiter", "src": str(S2_CKPT_ROOT / "exp_farm2_cross" / "latest.pt")},
    {"name": "farm_wB_counter", "role": "main",      "src": str(S2_CKPT_ROOT / "farm_wB_counter" / "ckpt_u900.pt")},
]

S2_15_MEMBERS: List[Dict[str, str]] = [*M4_MEMBERS, *S2_EXTRA_MEMBERS]

# Step 3.2A 11-member Foundation League & explicit balanced weights (sums exactly to 1.00)
FOUNDATION_WEIGHTS: Dict[str, float] = {
    "exp_farm2_cross": 0.16,
    "farm_s2_combat": 0.10,
    "farm_s1_macro": 0.10,
    "r17_s4_jugg_macro": 0.10,
    "r17_s1_gen": 0.09,
    "r16_s1_gen": 0.09,
    "exp_r17a_cross": 0.08,
    "r16_s6_counter_b": 0.08,
    "r17_s2_jugg_def": 0.07,
    "r17_s3_tempo_jugg": 0.07,
    "exp_r17a_self": 0.06,
}

# Step 3.2B 15-member Stage-3 Wave-A explicit floors & exp_r17a_cross cap
S3_WAVE_A_FLOORS: Dict[str, float] = {
    "exp_farm2_cross": 0.20,
    "exp_farm2_self": 0.10,
    "exp_r17a_cross": 0.10,
    "r17_s1_gen": 0.08,
    "r16_s1_gen": 0.08,
    "exp_r16_self": 0.06,
    "r17_s4_jugg_macro": 0.06,
    "farm_s1_macro": 0.05,
    "farm_s2_combat": 0.05,
    "farm_wB_counter": 0.04,
}
S3_WAVE_A_FARMING_MAINS = ("farm_s1_macro", "farm_s2_combat", "farm_wB_counter")

# Step 3.3 Conditional Wave-B explicit floors (19-member pool)
S3_WAVE_B_FLOORS: Dict[str, float] = {
    "exp_farm3_cross": 0.22,
    "exp_farm3_self": 0.18,
    "exp_farm2_cross": 0.12,
    "exp_r17a_cross": 0.10,
    "r17_s1_gen": 0.07,
    "r16_s1_gen": 0.07,
    "farm_s3_macro": 0.06,
    "farm_s3_combat": 0.06,
}


# =============================================================================
# Core Utilities
# =============================================================================

def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _log(msg: str) -> None:
    line = f"[{_utc_now()}][OffsideFarmS3] {msg}"
    print(line, flush=True)
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    with open(LOG_ROOT / "campaign.log", "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _done_path(tag: str) -> Path:
    return LOG_ROOT / f".done_{tag}.json"


def _is_done(tag: str) -> bool:
    return _done_path(tag).is_file()


def _mark_done(tag: str, info: Mapping[str, Any]) -> None:
    _write_json_atomic(_done_path(tag), {"tag": tag, "completed_utc": _utc_now(), **dict(info)})


def _verify_env() -> str:
    sh = str(btdb_env.sim_hash(DATA_DIR, [OFFSIDE_MAP]))
    if sh != EXPECTED_SIM_HASH:
        raise RuntimeError(f"sim_hash mismatch: got {sh}, expected {EXPECTED_SIM_HASH}")
    CKPT_ROOT.mkdir(parents=True, exist_ok=True)
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    for req in (
        REPO_ROOT / OFFSIDE_MAP,
        REPO_ROOT / FORK_ARCHIVE_TRAIN,
        REPO_ROOT / FORK_ARCHIVE_EVAL,
        REPO_ROOT / V4_SPARRING_DIR,
        S2_PAYOFF_CACHE,
        S2_PAYOFF_15X15_LP,
    ):
        if not req.exists():
            raise FileNotFoundError(f"Missing required asset: {req}")
    for m in S2_15_MEMBERS:
        if not Path(m["src"]).is_file():
            raise FileNotFoundError(f"Missing required checkpoint ({m['name']}): {m['src']}")
    return sh


def _copy_if_changed(src: Path, dst: Path) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    src_sha = sha256_file(src)
    if dst.is_file() and sha256_file(dst) == src_sha:
        return src_sha
    shutil.copy2(src, dst)
    dst_sha = sha256_file(dst)
    if dst_sha != src_sha:
        raise RuntimeError(f"SHA256 mismatch copying {src} -> {dst}")
    return dst_sha


def _run_cmd(cmd: Sequence[str], *, desc: str, log_path: Optional[Path] = None) -> float:
    cmd_list = [str(c) for c in cmd]
    _log(f"[CMD] {desc}: {' '.join(cmd_list)}")
    t0 = time.perf_counter()
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(f"\n=== [{desc}] {' '.join(cmd_list)} ===\n")
            fh.flush()
            proc = subprocess.Popen(
                cmd_list,
                cwd=str(REPO_ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                fh.write(line)
                fh.flush()
            rc = proc.wait()
    else:
        rc = subprocess.call(cmd_list, cwd=str(REPO_ROOT))
    dt = time.perf_counter() - t0
    _log(f"[CMD DONE] {desc} -> rc={rc} ({dt:.1f}s)")
    if rc != 0:
        raise RuntimeError(f"Command failed (rc={rc}): {desc}")
    return dt


def eval_offside_suite(ckpt_path: Path, tier: str, out_stem: str) -> Dict[str, Any]:
    out_json = LOG_ROOT / f"{out_stem}.json"
    out_md = LOG_ROOT / f"{out_stem}.md"
    out_log = LOG_ROOT / f"{out_stem}.log"
    done_tag = f"eval_{tier}_{out_stem}"
    if _is_done(done_tag) and out_json.is_file():
        _log(f"[EVAL CACHED] {out_stem} ({tier}) already done.")
        return _read_json(out_json)
    cmd = [
        PY_EXE,
        "scripts/eval_offside_farm_suite.py",
        "--ckpt", str(ckpt_path),
        "--tier", tier,
        "--out-json", str(out_json),
        "--out-md", str(out_md),
    ]
    dt = _run_cmd(cmd, desc=f"eval_offside_farm_suite ({tier}) {out_stem}", log_path=out_log)
    rep = _read_json(out_json)
    _mark_done(done_tag, {"ckpt": str(ckpt_path), "tier": tier, "out_json": str(out_json), "elapsed_s": round(dt, 1)})
    return rep


def _extract_fast_summary(rep: Mapping[str, Any]) -> Dict[str, Any]:
    m1 = rep["modules"]["m1_farming_telemetry"]["pooled_full_games"]
    m2 = rep["modules"]["m2_bot_combat"]
    m3 = rep["modules"]["m3_v4_suite"]
    m4 = rep["modules"]["m4_v5_gauntlet"]
    m5 = rep["modules"]["m5_late_forks"]
    m5_rand = m5["opponents"]["v5_randlock_anchor"]
    m5_tel = m5_rand["telemetry"]
    gates = rep["gates"]
    return {
        "fast_passed": int(gates["fast_stop_gate"]["passed_count"]),
        "fast_total": int(gates["fast_stop_gate"]["total_count"]),
        "seed_passed": int(gates["seed_gate"]["passed_count"]),
        "seed_total": int(gates["seed_gate"]["total_count"]),
        "early_farm_pct": float(m1["early_farm_pct"]),
        "farm_pct": float(m1["farm_pct"]),
        "max_20_plus": float(m1["max_20_plus"]),
        "conv_ratio": float(m1["conv_ratio"]),
        "upg_farm_p1": float(m1["upg_farm_p1"]),
        "first_20_r": float(m1["mean_first_20_round_r8"]) if m1["mean_first_20_round_r8"] is not None else 0.0,
        "second_20_r": float(m1["mean_second_20_round_r12"]) if m1["mean_second_20_round_r12"] is not None else 0.0,
        "peak_30_r18": float(m1["peak_30_plus_r18"]) if m1["peak_30_plus_r18"] is not None else 0.0,
        "peak_42_r22": float(m1["peak_42_brf_r22"]) if m1["peak_42_brf_r22"] is not None else 0.0,
        "sell_def_pct": float(m1["farm_sell_to_defend_pct"]) if m1["farm_sell_to_defend_pct"] is not None else 0.0,
        "smfc_per_g": float(m1["smfc_per_g"]),
        "gz_per_g": float(m1["gz_per_g"]),
        "dfa_ref_wr": float(m2["dfa_ref"]["wr_pct"]),
        "r13_pun_wr": float(m2["r13_punisher"]["wr_pct"]),
        "m3_macro_wr": float(m3["matches"]["v4_macro_v1"]["score_pct"]),
        "m3_c3_wr": float(m3["matches"]["c3_t128_fork25"]["score_pct"]),
        "m4_mean_wr": float(m4["mean_score_pct"]),
        "m4_farmed_wr": float(m4["pooled_farmed_vs_zero_farm"]["farmed"]["wr_pct"])
        if m4["pooled_farmed_vs_zero_farm"]["farmed"]["wr_pct"] is not None else 0.0,
        "m4_farmed_rate": float(m4["pooled_farmed_vs_zero_farm"]["farmed"]["share_pct"]),
        "m5_randlock_wr": float(m5_rand["score_pct"]),
        "m5_smfc": float(m5_tel["smfc_per_g"]),
        "m5_gz": float(m5_tel["gz_per_g"]),
        "m5_peak_30": float(m5_tel["peak_30_plus_r18"]) if m5_tel["peak_30_plus_r18"] is not None else 0.0,
        "m5_peak_42": float(m5_tel["peak_42_brf_r22"]) if m5_tel["peak_42_brf_r22"] is not None else 0.0,
        "m5_net_brf": float(m5_tel["net_new_42_brf"]),
    }


# =============================================================================
# M5d Stress Probe (R18-R28 BRF+ZOMG Archive vs DfaRef / Grandmaster)
# =============================================================================

@torch.no_grad()
def eval_m5d_bot_forks(
    ckpt_path: Path,
    *,
    bot_mode: int,
    bot_label: str,
    n_games: int,
    out_stem: str,
    seed: int = 35001,
    batch_size: int = 128,
) -> Dict[str, Any]:
    """
    Runs mirror-balanced (`base+twin` consecutive pairs) M5d stress evaluation on
    `data/fork_archives/offside_v2026_5_r18_28_brf_gz_eval.btdbarch` against a native
    Rust scripted bot (`DfaRef` mode=26 or `Grandmaster` mode=21).
    """
    out_json = M5D_EVAL_DIR / f"{out_stem}.json"
    done_tag = f"m5d_{out_stem}"
    if _is_done(done_tag) and out_json.is_file():
        _log(f"[M5d CACHED] {out_stem} already done.")
        return _read_json(out_json)

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    sim2real_mask = build_sim2real_obs_mask(int(V5_OBS_DIM), device, amp_dtype)

    subject = load_v5_policy(
        str(ckpt_path),
        label_override=out_stem,
        device=device,
        amp_dtype=amp_dtype,
        expected_sim_hash=EXPECTED_SIM_HASH,
        allow_hash_mismatch=False,
    )
    place_mode = str(subject.model.spatial_arch)

    n_even = max(2, int(n_games) - (int(n_games) % 2))
    snaps, snap_meta = select_stratified_fork_snaps(
        str(REPO_ROOT / FORK_ARCHIVE_EVAL), n_even, seed=seed
    )
    eff_games = len(snaps)
    eff_batch = max(1, min(int(batch_size), eff_games))

    env_seed = (int(seed) * 1000003 + int(bot_mode) * 131 + 17) & 0xFFFFFFFFFFFFFFFF
    env = btdb_env.VecOffsideEnv(
        DATA_DIR, eff_batch, H2H_FRAME_SKIP, H2H_MAX_TICKS, int(bot_mode), 0.0, False,
        [OFFSIDE_MAP], 0, True, False, env_seed,
    )
    if subject.meta.get("disable_reserve", False):
        env.set_disable_reserve(True)
    if subject.meta.get("wait1_only", False):
        env.set_wait1_only(True)

    bm64 = _make_bit_masks_64(device)
    bm24 = _make_bit_masks_24(device)
    bm16 = _make_bit_masks_16(device)
    runner = V5PolicyRunner(subject, env, place_mode, device, amp_dtype, bm64, bm24, bm16)

    obs_np = np.empty((eff_batch, V5_OBS_DIM), dtype=np.uint16)
    tm_np = np.empty((eff_batch, V5_NUM_TYPES), dtype=np.bool_)
    pm_np = np.empty((eff_batch, V5_NUM_PTR_TYPES), dtype=np.uint32)
    cand_np = np.empty((eff_batch, 3, 2), dtype=np.uint64) if place_mode == "oracle_ptr" else None
    cb_np = np.empty((eff_batch, 3, SPATIAL_WORDS), dtype=np.uint64) if place_mode == "resunet_micro" else None
    rew_np = np.empty((eff_batch,), dtype=np.float32)
    done_np = np.empty((eff_batch,), dtype=np.float32)
    rnd_np = np.empty((eff_batch,), dtype=np.int32)
    win_np = np.empty((eff_batch,), dtype=np.int32)
    aw_np = np.ones((eff_batch,), dtype=np.uint8)
    dt_np = np.ones((eff_batch,), dtype=np.uint8)
    mids_np = np.zeros((eff_batch,), dtype=np.int64)

    store = GameTelemetryStore.allocate(eff_games)
    max_steps = (H2H_MAX_TICKS // max(H2H_FRAME_SKIP, 1)) + 16
    cursor = 0

    while cursor < eff_games:
        take = min(eff_batch, eff_games - cursor)
        env.reset_v5_into_bf16(
            obs_np, tm_np, pm_np,
            place_mode=place_mode,
            cand_bits_p0=cand_np,
            coarse_bits_p0=cb_np,
            map_ids=mids_np,
        )
        for i in range(take):
            env.restore_env(i, snaps[cursor + i])
        env.extract_obs_v5_into_bf16(
            obs_np, tm_np, pm_np,
            place_mode=place_mode,
            cand_bits_p0=cand_np,
            coarse_bits_p0=cb_np,
            map_ids=mids_np,
        )
        aw_np.fill(1)
        for i in range(take):
            rnd_np[i] = int(getattr(snaps[cursor + i], "round", 18))
        h, z_gpu = runner.init_hidden(eff_batch)
        tracker = BatchFarmTracker(eff_batch, take)

        for step_i in range(max_steps):
            if tracker.finished.all():
                break
            obs_priv_g = torch.from_numpy(obs_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
            obs_act_g = apply_v5_sim2real(obs_priv_g, sim2real_mask)
            tm_g = torch.from_numpy(tm_np).to(device, non_blocking=True)
            pm_g = torch.from_numpy(pm_np.view(np.int32)).to(device, non_blocking=True)
            pb_src = cand_np if place_mode == "oracle_ptr" else cb_np
            pb_g = torch.from_numpy(pb_src.view(np.int64)).to(device, non_blocking=True)
            mi_g = torch.from_numpy(mids_np).to(device, non_blocking=True)
            aw_bool = aw_np > 0
            aw_g = torch.from_numpy(aw_bool).to(device, non_blocking=True)

            snap = tracker.observe_pre_action(obs_priv_g, rnd_np, step_i)
            at_np, a1_np, a2_np, h, _ = runner.act(
                env, 0, obs_priv_g, obs_act_g, tm_g, pm_g, pb_g, mi_g, mids_np, aw_bool, aw_g, h, z_gpu, False,
                probe_r14_active_mask=None,
            )
            tracker.record_actions(snap, aw_bool, at_np, a1_np)

            env.step_v5_into_bf16(
                at_np, a1_np, a2_np,
                None, None, None,
                obs_np, tm_np, pm_np,
                rew_np, done_np, rnd_np, win_np, aw_np, dt_np,
                place_mode=place_mode,
                cand_bits_p0=cand_np,
                coarse_bits_p0=cb_np,
                map_ids=mids_np,
            )
            done_mask = done_np > 0.5
            if done_mask.any():
                tracker.commit_done(done_mask, win_np, rnd_np, store, cursor, subject_is_p0=True)
                h[:, torch.from_numpy(done_mask).to(device), :] = 0.0

        cursor += take

    wdl = summarize_wdl_scores(store.outcomes, n_boot=5000, boot_seed=seed + int(bot_mode))
    telem = summarize_telemetry(store)

    # Paired base+twin bootstrap CI and exact base-vs-twin skew
    n_pairs = eff_games // 2
    scores_all = np.where(store.outcomes > 0, 1.0, np.where(store.outcomes == 0, 0.5, 0.0))
    base_scores = scores_all[0 : 2 * n_pairs : 2]
    twin_scores = scores_all[1 : 2 * n_pairs : 2]
    pair_means = 0.5 * (base_scores + twin_scores)
    mean_p = float(pair_means.mean())
    ci_lo_p, ci_hi_p, _ = paired_bootstrap_ci(base_scores, twin_scores, n_boot=5000, seed=seed + 77)
    base_wr = 100.0 * float(base_scores.mean())
    twin_wr = 100.0 * float(twin_scores.mean())
    skew_pp = round(base_wr - twin_wr, 2)

    dt = time.perf_counter() - t0
    res = {
        "timestamp_utc": _utc_now(),
        "ckpt": str(ckpt_path),
        "archive": FORK_ARCHIVE_EVAL,
        "bot_label": bot_label,
        "bot_mode": int(bot_mode),
        "games": eff_games,
        "pairs": n_pairs,
        "wins": int(wdl["wins"]),
        "draws": int(wdl["draws"]),
        "losses": int(wdl["losses"]),
        "wdl": f"{wdl['wins']}-{wdl['draws']}-{wdl['losses']}",
        "wr_pct": round(100.0 * mean_p, 2),
        "paired_ci95_pct": [round(100.0 * ci_lo_p, 2), round(100.0 * ci_hi_p, 2)],
        "base_wr_pct": round(base_wr, 2),
        "twin_wr_pct": round(twin_wr, 2),
        "seat_skew_pp": skew_pp,
        "telemetry": telem,
        "elapsed_s": round(dt, 1),
    }
    _write_json_atomic(out_json, res)
    _mark_done(done_tag, {"out_json": str(out_json), "wr_pct": res["wr_pct"], "gz_per_g": telem["gz_per_g"]})
    _log(
        f"[M5d {out_stem}] vs {bot_label}(m={bot_mode}) ({eff_games}g): "
        f"{res['wdl']} ({res['wr_pct']:.2f}%, CI95=[{res['paired_ci95_pct'][0]:.1f},{res['paired_ci95_pct'][1]:.1f}]%, "
        f"skew={skew_pp:+.2f}pp) | GZ={telem['gz_per_g']:.2f}/g SMFC={telem['smfc_per_g']:.2f}/g "
        f"Peak30={telem['peak_30_plus_r18']} Peak42={telem['peak_42_brf_r22']} NetBRF={telem['net_new_42_brf']:.3f} "
        f"AvgR={telem['avg_round']:.1f} ({dt:.1f}s)"
    )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res


@torch.no_grad()
def eval_probe_h2h_100g(
    subject_ckpt: Path,
    opp_ckpt: Path,
    *,
    opp_label: str,
    out_stem: str,
    sim_hash: str,
    seed: int = 36001,
    n_games: int = 100,
) -> Dict[str, Any]:
    """Quick 100g paired-seed mirrored H2H probe (e.g. vs exp_farm2_cross / exp_farm3_cross)."""
    out_json = PROBE_H2H_DIR / f"{out_stem}.json"
    done_tag = f"probe_h2h_{out_stem}"
    if _is_done(done_tag) and out_json.is_file():
        return _read_json(out_json)

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    sim2real_mask = build_sim2real_obs_mask(int(V5_OBS_DIM), device, amp_dtype)

    model_a, meta_a = _load_v5_for_eval(
        subject_ckpt, device, amp_dtype, strategy_z="", expected_sim_hash=sim_hash, allow_hash_mismatch=True
    )
    model_b, meta_b = _load_v5_for_eval(
        opp_ckpt, device, amp_dtype, strategy_z="", expected_sim_hash=sim_hash, allow_hash_mismatch=True
    )
    res = evaluate_v5_h2h_pair(
        model_a, model_b, DATA_DIR, [OFFSIDE_MAP],
        n_games, min(H2H_BATCH_SIZE, n_games), H2H_FRAME_SKIP, H2H_MAX_TICKS,
        False, sim2real_mask, device, amp_dtype,
        z_a=str(meta_a.get("strategy_z", "")),
        z_b=str(meta_b.get("strategy_z", "")),
        forbid_farm_a=bool(meta_a.get("forbid_farm", False)),
        forbid_farm_b=bool(meta_b.get("forbid_farm", False)),
        disable_reserve_a=bool(meta_a.get("disable_reserve", False)),
        disable_reserve_b=bool(meta_b.get("disable_reserve", False)),
        wait1_only_a=bool(meta_a.get("wait1_only", False)),
        wait1_only_b=bool(meta_b.get("wait1_only", False)),
        seed=seed,
    )
    dt = time.perf_counter() - t0
    payload = {
        "timestamp_utc": _utc_now(),
        "subject": str(subject_ckpt),
        "opponent": opp_label,
        "opponent_ckpt": str(opp_ckpt),
        "games": n_games,
        "wdl": f"{res['a_wins']}-{res['draws']}-{res['b_wins']}",
        "wr_pct": float(res["wr_pct"]),
        "paired_ci95_pct": [float(res["paired_ci_lo_pct"]), float(res["paired_ci_hi_pct"])],
        "seat_skew_pp": float(res["seat_skew_pp"]),
        "avg_round": float(res["avg_round"]),
        "elapsed_s": round(dt, 1),
    }
    _write_json_atomic(out_json, payload)
    _mark_done(done_tag, {"out_json": str(out_json), "wr_pct": payload["wr_pct"]})
    _log(
        f"[ProbeH2H {out_stem}] vs {opp_label} ({n_games}g): {payload['wdl']} "
        f"({payload['wr_pct']:.2f}%, CI95=[{payload['paired_ci95_pct'][0]:.1f},{payload['paired_ci95_pct'][1]:.1f}]%, "
        f"skew={payload['seat_skew_pp']:+.2f}pp, avgR={payload['avg_round']:.1f}, {dt:.1f}s)"
    )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return payload


# =============================================================================
# Payoff Matrix Cache & 400g H2H Utilities (Reuses Stage-2 15x15 Cache!)
# =============================================================================

def _import_s2_15x15_cache(
    members_15: Sequence[Mapping[str, Any]],
    dst_cache: PayoffMatrixCache,
    sim_hash: str,
) -> int:
    """Imports all 105 verified 400g mirrored pairs from Stage-2 payoff cache into Stage-3 cache."""
    src_cache = PayoffMatrixCache(S2_PAYOFF_CACHE)
    shas = [str(m["sha256"]) for m in members_15]
    imported = 0
    for i in range(len(members_15)):
        for j in range(i + 1, len(members_15)):
            sa, sb = shas[i], shas[j]
            if dst_cache.has(sa, sb, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END):
                continue
            r_ab = src_cache.get(sa, sb, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
            r_ba = src_cache.get(sb, sa, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
            if r_ab is not None and r_ba is not None:
                dst_cache.put_symmetric_pair(
                    sa, sb, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END,
                    r_ab, r_ba, auto_save=False,
                )
                imported += 1
    dst_cache.save()
    return imported


def _import_m4_from_full_eval(
    subject_sha: str,
    full_eval_json: Path,
    m4_shas_by_name: Mapping[str, str],
    cache: PayoffMatrixCache,
    sim_hash: str,
) -> int:
    data = _read_json(full_eval_json)
    matches = data["modules"]["m4_v5_gauntlet"]["matches"]
    imported = 0
    for opp_name, opp_sha in m4_shas_by_name.items():
        if opp_name not in matches:
            raise KeyError(f"Missing M4 opponent '{opp_name}' in {full_eval_json}")
        m = matches[opp_name]
        w, d, l = int(m["wins"]), int(m["draws"]), int(m["losses"])
        if (w + d + l) != H2H_GAMES:
            raise ValueError(f"Expected {H2H_GAMES}g for {opp_name}, got {w + d + l}")
        tel = m.get("telemetry", {})
        ci = m.get("paired_ci95_pct") or m.get("wilson_ci95_pct") or [0.0, 100.0]
        rec_ab = {
            "w": w,
            "d": d,
            "l": l,
            "score": round(float(m["score_pct"]) / 100.0, 6),
            "ci_lo": round(float(ci[0]) / 100.0, 6),
            "ci_hi": round(float(ci[1]) / 100.0, 6),
            "avg_r": float(tel.get("avg_round", 0.0)),
            "r20_pct": float(tel.get("r20_pct", 0.0)),
            "upg_farm_p1": float(tel.get("upg_farm_p1", 0.0)),
            "net_max_20": float(tel.get("max_20_plus", 0.0)),
            "a_as_p0_wr_pct": float(m.get("as_p0_wr_pct", m["score_pct"])),
            "a_as_p1_wr_pct": float(m.get("as_p1_wr_pct", m["score_pct"])),
            "seat_skew_pp": float(m.get("seat_skew_pp", 0.0)),
            "seat_skew_z": float(m.get("seat_skew_z", 0.0)),
        }
        if "pair_scores" in m and m["pair_scores"]:
            rec_ab["seed_scores"] = list(m["pair_scores"])
        cache.put_symmetric_pair(
            subject_sha, opp_sha, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END,
            rec_ab, auto_save=False,
        )
        imported += 1
    cache.save()
    return imported


def _eval_missing_h2h_pairs_gpu(
    population: Sequence[Mapping[str, Any]],
    cache: PayoffMatrixCache,
    sim_hash: str,
    *,
    tag_prefix: str,
    seed_base: int,
) -> int:
    shas = [str(m["sha256"]) for m in population]
    missing = cache.missing_pairs(shas, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    if not missing:
        _log(f"[H2H:{tag_prefix}] 0 missing pairs (all cached).")
        return 0

    _log(f"[H2H:{tag_prefix}] Evaluating {len(missing)} missing 400g paired-seed mirrored Offside pairs on GPU...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    sim2real_mask = build_sim2real_obs_mask(int(V5_OBS_DIM), device, amp_dtype)

    needed = sorted({idx for pair in missing for idx in pair})
    loaded: Dict[int, Tuple[Any, Dict[str, Any]]] = {}
    for idx in needed:
        mem = population[idx]
        p = Path(str(mem.get("league_path") or mem["path"]))
        model, meta = _load_v5_for_eval(
            p, device, amp_dtype, strategy_z="", expected_sim_hash=sim_hash, allow_hash_mismatch=True
        )
        loaded[idx] = (model, meta)

    PAIR_EVAL_DIR.mkdir(parents=True, exist_ok=True)
    for k_idx, (i, j) in enumerate(missing, 1):
        ma, mb = population[i], population[j]
        na, nb = str(ma["name"]), str(mb["name"])
        model_a, meta_a = loaded[i]
        model_b, meta_b = loaded[j]
        pair_seed = int(seed_base + i * 100 + j)
        t0 = time.perf_counter()
        res = evaluate_v5_h2h_pair(
            model_a, model_b, DATA_DIR, [OFFSIDE_MAP],
            H2H_GAMES, H2H_BATCH_SIZE, H2H_FRAME_SKIP, H2H_MAX_TICKS,
            False, sim2real_mask, device, amp_dtype,
            z_a=str(meta_a.get("strategy_z", "")),
            z_b=str(meta_b.get("strategy_z", "")),
            forbid_farm_a=bool(meta_a.get("forbid_farm", False)),
            forbid_farm_b=bool(meta_b.get("forbid_farm", False)),
            disable_reserve_a=bool(meta_a.get("disable_reserve", False)),
            disable_reserve_b=bool(meta_b.get("disable_reserve", False)),
            wait1_only_a=bool(meta_a.get("wait1_only", False)),
            wait1_only_b=bool(meta_b.get("wait1_only", False)),
            seed=pair_seed,
        )
        dt = time.perf_counter() - t0
        rec_ab = {
            "w": int(res["a_wins"]),
            "d": int(res["draws"]),
            "l": int(res["b_wins"]),
            "score": round(float(res["wr_pct"]) / 100.0, 6),
            "ci_lo": round(float(res["paired_ci_lo_pct"]) / 100.0, 6),
            "ci_hi": round(float(res["paired_ci_hi_pct"]) / 100.0, 6),
            "avg_r": float(res["avg_round"]),
            "r20_pct": float(res["r20_pct"]),
            "upg_farm_p1": 0.0,
            "net_max_20": 0.0,
            "seed_scores": list(res["pair_scores"]),
            "a_as_p0_wr_pct": float(res["a_as_p0_wr_pct"]),
            "a_as_p1_wr_pct": float(res["a_as_p1_wr_pct"]),
            "seat_skew_pp": float(res["seat_skew_pp"]),
            "seat_skew_z": float(res["seat_skew_z"]),
        }
        cache.put_symmetric_pair(
            str(ma["sha256"]), str(mb["sha256"]), sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END,
            rec_ab, auto_save=True,
        )
        _write_json_atomic(
            PAIR_EVAL_DIR / f"{tag_prefix}_{na}_vs_{nb}.json",
            {
                "timestamp_utc": _utc_now(),
                "a": na,
                "b": nb,
                "a_sha256": str(ma["sha256"]),
                "b_sha256": str(mb["sha256"]),
                "seed": pair_seed,
                "sim_hash": sim_hash,
                "mask_version": V5_MASK_VERSION,
                "result": res,
            },
        )
        _log(
            f"[H2H:{tag_prefix} {k_idx:2d}/{len(missing)}] {na} vs {nb}: "
            f"{res['a_wins']}-{res['draws']}-{res['b_wins']} ({res['wr_pct']:.2f}%, "
            f"paired95=[{res['paired_ci_lo_pct']:.1f},{res['paired_ci_hi_pct']:.1f}]%, "
            f"skew={res['seat_skew_pp']:+.2f}pp, avgR={res['avg_round']:.2f}, {dt:.1f}s)"
        )

    loaded.clear()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return len(missing)


def _solve_and_export_lp(
    pop: Sequence[Mapping[str, Any]],
    cache: PayoffMatrixCache,
    sim_hash: str,
    out_json: Path,
    phase: str,
) -> Dict[str, Any]:
    names = [str(m["name"]) for m in pop]
    shas = [str(m["sha256"]) for m in pop]
    missing = cache.missing_pairs(shas, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    if missing:
        raise RuntimeError(f"{phase}: {len(missing)} missing pairs in matrix!")
    M, _, _ = cache.build_matrix(shas, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    cells = cache.build_cells_map(shas, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    elig_idx = [i for i, m in enumerate(pop) if str(m["role"]) == "main"]
    dm = solve_restricted_minimax_deploy(M, eligible_indices=elig_idx, names=names)
    sym_nash = solve_symmetric_nash(M, n_boot=0)

    export_v5_payoff_json(
        out_json,
        names,
        dm["weights"],
        M,
        meta={
            "phase": phase,
            "sim_hash": sim_hash,
            "mask_version": V5_MASK_VERSION,
            "games_per_pair": H2H_GAMES,
            "solver": "restricted_minimax_deploy_exact_lp",
            "paths": {str(m["name"]): str(m.get("league_path") or m["path"]) for m in pop},
            "roles": {str(m["name"]): str(m["role"]) for m in pop},
            "cells": cells,
            "symmetric_nash": sym_nash.to_dict(names),
        },
        deploy_minimax=dm,
    )
    _log(
        f"[{phase}] Exact LP ({len(pop)}x{len(pop)}, {len(elig_idx)} mains): "
        f"minimax_att_wr={100.0 * dm['minimax_attacker_wr']:.2f}% "
        f"(worst={dm['worst_attacker_name']}, eff_sup={dm['eff_support']:.2f})\n"
        f"  Weights: "
        + ", ".join(f"{k}={100.0 * v:.2f}%" for k, v in dm["weights_by_name"].items() if v > 1e-4)
    )
    return {
        "names": names,
        "M": M.tolist(),
        "minimax_attacker_wr_pct": round(100.0 * float(dm["minimax_attacker_wr"]), 4),
        "worst_attacker_name": str(dm["worst_attacker_name"]),
        "eff_support": round(float(dm["eff_support"]), 4),
        "weights_pct": {k: round(100.0 * float(v), 4) for k, v in dm["weights_by_name"].items()},
        "attacker_wrs_pct": {k: round(100.0 * float(v), 4) for k, v in dm["attacker_wr_by_name"].items()},
        "symmetric_nash": sym_nash.to_dict(names),
        "payoff_json": str(out_json),
    }


def _populate_league(members: Sequence[Mapping[str, str]], dst_dir: Path, *, clean: bool = True) -> List[Dict[str, Any]]:
    if clean and dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    pop: List[Dict[str, Any]] = []
    for m in members:
        src = Path(m["src"])
        dst = dst_dir / f"{m['name']}.pt"
        digest = _copy_if_changed(src, dst)
        pop.append({
            "name": m["name"],
            "role": m["role"],
            "path": str(src.resolve()),
            "league_path": dst.as_posix(),
            "sha256": digest,
        })
    return pop


def _parse_dagger_final_metrics(log_path: Path) -> Dict[str, Any]:
    if not log_path.is_file():
        return {}
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    dagger_lines = [ln for ln in lines if "[DAGGER " in ln]
    if not dagger_lines:
        return {}
    last = dagger_lines[-1]
    out: Dict[str, Any] = {"final_line": last}
    m_acc = re.search(r"Acc\(all/nw/ptr/cand\)=\s*([0-9.]+)/\s*([0-9.]+)/\s*([0-9.]+)/\s*([0-9.]+)%", last)
    if m_acc:
        out["acc_all_pct"] = float(m_acc.group(1))
        out["acc_nw_pct"] = float(m_acc.group(2))
        out["acc_ptr_pct"] = float(m_acc.group(3))
        out["acc_cand_pct"] = float(m_acc.group(4))
    m_fg = re.search(r"Acc\(FarmUpg/GZ\)=\s*([0-9.]+%|n/a)/\s*([0-9.]+%|n/a)", last)
    if m_fg:
        out["acc_farm_upg"] = m_fg.group(1)
        out["acc_gz"] = m_fg.group(2)
    m_vf = re.search(r"VF_BCE=([0-9.]+)", last)
    if m_vf:
        out["vf_bce"] = float(m_vf.group(1))
    m_rwr = re.search(r"RollWR=\s*([0-9.]+)%", last)
    if m_rwr:
        out["roll_wr_pct"] = float(m_rwr.group(1))
    return out


# =============================================================================
# Step 3.1 — Class-Weighted Fork-Rich DAgger v3 (`v5_farm_seed_v3.pt`)
# =============================================================================

def run_step_3_1(sim_hash: str) -> Dict[str, Any]:
    tag = "step_3_1_seed_v3"
    if _is_done(tag) and SEED_V3_CKPT.is_file() and (LOG_ROOT / "seed_v3_fast.json").is_file():
        _log("[Step 3.1] Already completed; loading summary.")
        return _read_json(_done_path(tag))

    _log("=== STEP 3.1: Class-Weighted Fork-Rich DAgger v3 -> v5_farm_seed_v3.pt (mode=33, 300u) ===")
    opp_ckpts = [
        str(S2_CKPT_ROOT / "exp_farm2_cross" / "latest.pt"),
        str(R17_WAVE_B_DIR / "r17_s2_jugg_def.pt"),
        str(R17_WAVE_B_DIR / "exp_r17a_self.pt"),
        str(R17_WAVE_B_DIR / "r17_s4_jugg_macro.pt"),
    ]
    log_file = LOG_ROOT / "step3_1_dagger_v3.log"
    if not SEED_V3_CKPT.is_file():
        dt = _run_cmd(
            [
                PY_EXE, "rl/clone_v4_to_v5.py",
                "--teacher-mode", "dfa_ref",
                "--map-summary-dim", "48",
                "--map-paths", OFFSIDE_MAP,
                "--mode", "33",
                "--nonwait-weight", "3.0",
                "--macro-verb-weight", "8.0",
                "--label-smooth", "0.005",
                "--label-smooth-wait-only",
                "--fork-archive", FORK_ARCHIVE_TRAIN,
                "--fork-prob", "0.45",
                "--fork-include-bots",
                "--fork-burnin", "12",
                "--opp-v5-ckpts", *opp_ckpts,
                "--allow-hash-mismatch",
                "--num-envs", "512",
                "--rollout-steps", "128",
                "--updates", "300",
                "--epochs", "3",
                "--minibatches", "8",
                "--beta-start", "1.0",
                "--beta-end", "0.10",
                "--lr", "1.5e-3",
                "--lr-end", "1.5e-4",
                "--sim2real",
                "--wait1-only",
                "--disable-reserve",
                "--seed", "342",
                "--log-every", "10",
                "--save-every", "50",
                "--tag", "v5_farm_seed_v3",
                "--out", str(SEED_V3_CKPT),
                "--log-file", str(log_file),
            ],
            desc="Step 3.1 Class-Weighted Fork-Rich DAgger v3 -> v5_farm_seed_v3.pt",
        )
    else:
        dt = 0.0
        _log(f"[Step 3.1] Reusing existing {SEED_V3_CKPT}")

    dagger_final = _parse_dagger_final_metrics(log_file)
    seed_rep = eval_offside_suite(SEED_V3_CKPT, "seed", "seed_v3_seed")
    fast_rep = eval_offside_suite(SEED_V3_CKPT, "fast", "seed_v3_fast")
    fast_sum = _extract_fast_summary(fast_rep)
    seed_m1 = seed_rep["modules"]["m1_farming_telemetry"]["pooled_full_games"]
    m5d_res = eval_m5d_bot_forks(
        SEED_V3_CKPT,
        bot_mode=BOT_MODE_DFA_REF,
        bot_label="DfaRef",
        n_games=100,
        out_stem="seed_v3_m5d_dfaref_100g",
        seed=35101,
    )

    info = {
        "sim_hash": sim_hash,
        "ckpt": str(SEED_V3_CKPT),
        "dagger_elapsed_s": round(dt, 1),
        "dagger_final_metrics": dagger_final,
        "seed_gate_passed": int(seed_rep["gates"]["seed_gate"]["passed_count"]),
        "seed_gate_total": int(seed_rep["gates"]["seed_gate"]["total_count"]),
        "seed_m1": {
            "early_farm_pct": float(seed_m1["early_farm_pct"]),
            "max_20_plus": float(seed_m1["max_20_plus"]),
            "conv_ratio": float(seed_m1["conv_ratio"]),
            "upg_farm_p1": float(seed_m1["upg_farm_p1"]),
            "first_20_r": seed_m1["mean_first_20_round_r8"],
            "peak_30_r18": seed_m1["peak_30_plus_r18"],
        },
        "fast_summary": fast_sum,
        "m5d_dfaref_100g": {
            "wdl": m5d_res["wdl"],
            "wr_pct": m5d_res["wr_pct"],
            "paired_ci95_pct": m5d_res["paired_ci95_pct"],
            "seat_skew_pp": m5d_res["seat_skew_pp"],
            "gz_per_g": m5d_res["telemetry"]["gz_per_g"],
            "smfc_per_g": m5d_res["telemetry"]["smfc_per_g"],
            "peak_30_r18": m5d_res["telemetry"]["peak_30_plus_r18"],
            "peak_42_r22": m5d_res["telemetry"]["peak_42_brf_r22"],
            "net_brf": m5d_res["telemetry"]["net_new_42_brf"],
        },
    }
    _log(
        f"[Step 3.1 VERIFY] Acc(FarmUpg/GZ)={dagger_final.get('acc_farm_upg')}/{dagger_final.get('acc_gz')} | "
        f"SeedGate={info['seed_gate_passed']}/{info['seed_gate_total']} "
        f"(Seed Max20={seed_m1['max_20_plus']:.2f}, 1st20={seed_m1['mean_first_20_round_r8']}) | "
        f"Fast: EF={fast_sum['early_farm_pct']:.1f}% Max20={fast_sum['max_20_plus']:.2f} "
        f"1st20={fast_sum['first_20_r']:.2f}R DfaRef={fast_sum['dfa_ref_wr']:.1f}% "
        f"R13={fast_sum['r13_pun_wr']:.1f}% M5={fast_sum['m5_randlock_wr']:.1f}% (GZ={fast_sum['m5_gz']:.2f}) | "
        f"M5d_DfaRef={m5d_res['wr_pct']:.1f}% (GZ={m5d_res['telemetry']['gz_per_g']:.2f}/g, "
        f"SMFC={m5d_res['telemetry']['smfc_per_g']:.2f}/g, NetBRF={m5d_res['telemetry']['net_new_42_brf']:.3f})"
    )
    _mark_done(tag, info)
    return info


# =============================================================================
# Step 3.2A — Intermediate Macro-Foundation Anchor (`farm_s3_macro_foundation`)
# =============================================================================

def _build_foundation_league_and_meta(sim_hash: str) -> Tuple[Path, List[Dict[str, Any]]]:
    s2_by_name = {m["name"]: m for m in S2_15_MEMBERS}
    ordered_names = list(FOUNDATION_WEIGHTS.keys())
    members_11 = [s2_by_name[nm] for nm in ordered_names]
    pop_11 = _populate_league(members_11, LEAGUE_FOUNDATION_DIR, clean=True)

    # Import Stage-2 15x15 cache and extract 11x11 matrix
    cache = PayoffMatrixCache(PAYOFF_CACHE_PATH)
    s2_pop = [
        {"name": m["name"], "role": m["role"], "path": m["src"], "sha256": sha256_file(Path(m["src"]))}
        for m in S2_15_MEMBERS
    ]
    n_imp = _import_s2_15x15_cache(s2_pop, cache, sim_hash)
    _log(f"[Foundation Meta] Imported {n_imp} verified 400g pairs from Stage-2 cache.")

    names_11 = [m["name"] for m in pop_11]
    shas_11 = [m["sha256"] for m in pop_11]
    miss = cache.missing_pairs(shas_11, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    if miss:
        raise RuntimeError(f"Foundation 11x11 matrix missing {len(miss)} pairs: {miss}")
    M_11, _, _ = cache.build_matrix(shas_11, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    cells_11 = cache.build_cells_map(shas_11, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)

    weights = np.array([FOUNDATION_WEIGHTS[nm] for nm in names_11], dtype=np.float64)
    assert abs(float(weights.sum()) - 1.0) < 1e-9, f"Foundation weights sum={weights.sum()}"
    eff_sup = float(1.0 / np.sum(np.square(weights)))

    out_meta = LOG_ROOT / "foundation_train_meta.json"
    export_v5_payoff_json(
        out_meta,
        names_11,
        weights,
        M_11,
        meta={
            "phase": "offside_farm_s3_foundation_train_meta",
            "sim_hash": sim_hash,
            "mask_version": V5_MASK_VERSION,
            "games_per_pair": H2H_GAMES,
            "solver": "explicit_balanced_stage3_foundation",
            "paths": {m["name"]: m["league_path"] for m in pop_11},
            "roles": {m["name"]: m["role"] for m in pop_11},
            "cells": cells_11,
            "eff_support": round(eff_sup, 4),
        },
    )
    _log(
        f"[Foundation Train Meta] eff_support={eff_sup:.2f} | "
        + ", ".join(f"{nm}={100.0 * FOUNDATION_WEIGHTS[nm]:.1f}%" for nm in names_11)
    )
    return out_meta, pop_11


def run_step_3_2a(sim_hash: str) -> Dict[str, Any]:
    tag = "step_3_2a_foundation"
    if _is_done(tag) and (FOUNDATION_SAVE_DIR / "ckpt_u800.pt").is_file():
        _log("[Step 3.2A] Already completed; loading summary.")
        return _read_json(_done_path(tag))

    _log("=== STEP 3.2A: Intermediate Macro-Foundation Anchor (farm_s3_macro_foundation, 800u, T=256, mode=33) ===")
    meta_json, _ = _build_foundation_league_and_meta(sim_hash)

    if not (FOUNDATION_SAVE_DIR / "ckpt_u800.pt").is_file():
        log_file = LOG_ROOT / "farm_s3_macro_foundation.log"
        dt = _run_cmd(
            [
                PY_EXE, "rl/train_v5.py",
                "--map-paths", OFFSIDE_MAP,
                "--map-summary-dim", "48",
                "--init-ckpt", str(SEED_V3_CKPT),
                "--save-dir", str(FOUNDATION_SAVE_DIR),
                "--run-name", "farm_s3_macro_foundation",
                "--league-dir", str(LEAGUE_FOUNDATION_DIR),
                "--league-frac", "0.72",
                "--pfsp-mode", "nash",
                "--payoff-json", str(meta_json),
                "--pfsp-k-sim", "6",
                "--pfsp-switch-every", "3",
                "--no-dual-selfplay",
                "--v4-league-dir", V4_SPARRING_DIR,
                "--v4-league-frac", "0.125",
                "--v4-allow-hash-mismatch",
                "--mode", "33",
                "--shaping", "0.0",
                "--sim2real",
                "--search-every", "0",
                "--wait1-only",
                "--disable-reserve",
                "--allow-hash-mismatch",
                "--num-envs", "512",
                "--rollout-steps", "256",
                "--updates", "800",
                "--ppo-epochs", "2",
                "--minibatches", "8",
                "--critic-warmup-updates", "40",
                "--lr", "1.2e-4",
                "--lr-end", "4e-5",
                "--critic-lr", "3e-4",
                "--ent-coef", "0.0025",
                "--ent-coef-end", "0.0006",
                "--sub-ent-mult", "0.05",
                "--clip-coef", "0.15",
                "--target-kl", "0.015",
                "--gamma", "1.0",
                "--gae-lambda", "0.998",
                "--kl-anchor-ckpt", str(SEED_V3_CKPT),
                "--kl-anchor-coef", "0.045",
                "--kl-anchor-coef-end", "0.015",
                "--kl-anchor-anneal-end", "800",
                "--kl-anchor-max-round", "14",
                "--kl-anchor-nonwait-mult", "8.0",
                "--fork-archive", FORK_ARCHIVE_TRAIN,
                "--fork-prob", "0.35",
                "--fork-prob-end", "0.25",
                "--fork-anneal-start", "200",
                "--fork-anneal-end", "700",
                "--fork-schedule", "linear",
                "--fork-include-bots",
                "--fork-burnin", "12",
                "--log-every", "10",
                "--save-every", "100",
                "--seed", "3101",
                "--log-file", str(log_file),
            ],
            desc="Step 3.2A Train farm_s3_macro_foundation (800u, T=256, mode=33)",
        )
    else:
        dt = 0.0
        _log("[Step 3.2A] ckpt_u800.pt already exists; running any missing probes.")

    exp_farm2_cross_pt = S2_CKPT_ROOT / "exp_farm2_cross" / "latest.pt"
    probes: Dict[str, Any] = {}
    for u in (200, 400, 600, 800):
        ck = FOUNDATION_SAVE_DIR / f"ckpt_u{u}.pt"
        rep = eval_offside_suite(ck, "fast", f"foundation_u{u:04d}_fast")
        fs = _extract_fast_summary(rep)
        h2h_x = eval_probe_h2h_100g(
            ck, exp_farm2_cross_pt,
            opp_label="exp_farm2_cross",
            out_stem=f"foundation_u{u:04d}_vs_exp_farm2_cross_100g",
            sim_hash=sim_hash,
            seed=36100 + u,
        )
        m5d = eval_m5d_bot_forks(
            ck,
            bot_mode=BOT_MODE_DFA_REF,
            bot_label="DfaRef",
            n_games=100,
            out_stem=f"foundation_u{u:04d}_m5d_dfaref_100g",
            seed=35200 + u,
        )
        probes[f"u{u}"] = {
            **fs,
            "vs_exp_farm2_cross_wr": float(h2h_x["wr_pct"]),
            "vs_exp_farm2_cross_wdl": h2h_x["wdl"],
            "m5d_dfaref_wr": float(m5d["wr_pct"]),
            "m5d_gz_per_g": float(m5d["telemetry"]["gz_per_g"]),
            "m5d_smfc_per_g": float(m5d["telemetry"]["smfc_per_g"]),
            "m5d_peak_30": m5d["telemetry"]["peak_30_plus_r18"],
            "m5d_peak_42": m5d["telemetry"]["peak_42_brf_r22"],
            "m5d_net_brf": float(m5d["telemetry"]["net_new_42_brf"]),
        }
        ps = probes[f"u{u}"]
        _log(
            f"[Foundation U{u}] Fast={ps['fast_passed']}/{ps['fast_total']} | "
            f"EF={ps['early_farm_pct']:.1f}% Max20={ps['max_20_plus']:.2f} Conv={ps['conv_ratio']:.3f} "
            f"1st20={ps['first_20_r']:.2f}R | DfaRef={ps['dfa_ref_wr']:.1f}% R13={ps['r13_pun_wr']:.1f}% | "
            f"M4={ps['m4_mean_wr']:.1f}% (F={ps['m4_farmed_wr']:.1f}%, {ps['m4_farmed_rate']:.0f}%) | "
            f"vs_expF2X={ps['vs_exp_farm2_cross_wr']:.1f}% | "
            f"M5d={ps['m5d_dfaref_wr']:.1f}% (GZ={ps['m5d_gz_per_g']:.2f}, SMFC={ps['m5d_smfc_per_g']:.2f})"
        )

    # Select BEST_FOUNDATION_CKPT: prefer u800, or u600 if u800 slipped >15% on Max 2-0+ below 2.0
    p600, p800 = probes["u600"], probes["u800"]
    u800_slipped = (p800["max_20_plus"] < 2.0) and (p800["max_20_plus"] < 0.85 * p600["max_20_plus"])
    u600_combat_ok = (p600["dfa_ref_wr"] >= 70.0) and (p600["m4_mean_wr"] >= p800["m4_mean_wr"] - 10.0)
    if u800_slipped and u600_combat_ok:
        best_u = 600
        reason = f"u800 Max 2-0+ slipped ({p600['max_20_plus']:.2f} -> {p800['max_20_plus']:.2f}); selecting stronger macro anchor u600"
    else:
        best_u = 800
        reason = f"u800 retained macro foundation (Max 2-0+={p800['max_20_plus']:.2f}, M4={p800['m4_mean_wr']:.1f}%, vs_expF2X={p800['vs_exp_farm2_cross_wr']:.1f}%)"

    best_ckpt = FOUNDATION_SAVE_DIR / f"ckpt_u{best_u}.pt"
    info = {
        "sim_hash": sim_hash,
        "train_elapsed_s": round(dt, 1),
        "train_meta_json": str(meta_json),
        "probes": probes,
        "best_foundation_u": best_u,
        "best_foundation_ckpt": str(best_ckpt.resolve()),
        "best_foundation_max20": float(probes[f"u{best_u}"]["max_20_plus"]),
        "selection_reason": reason,
    }
    _log(f"[BEST_FOUNDATION_CKPT] Selected ckpt_u{best_u}.pt: {reason}")
    _mark_done(tag, info)
    return info


# =============================================================================
# Step 3.2B — Stage-3 Wave-A Farming-Anchored Blended Dual & 2 Final Mains
# =============================================================================

def _build_stage3_wave_a_league_and_meta(sim_hash: str) -> Tuple[Path, List[Dict[str, Any]]]:
    pop_15 = _populate_league(S2_15_MEMBERS, LEAGUE_S3_WAVE_A_DIR, clean=True)
    cache = PayoffMatrixCache(PAYOFF_CACHE_PATH)
    n_imp = _import_s2_15x15_cache(pop_15, cache, sim_hash)
    _log(f"[Stage3 Wave-A Meta] Imported {n_imp} verified 400g pairs from Stage-2 cache.")

    names_15 = [m["name"] for m in pop_15]
    shas_15 = [m["sha256"] for m in pop_15]
    miss = cache.missing_pairs(shas_15, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    if miss:
        raise RuntimeError(f"Stage3 Wave-A 15x15 matrix missing {len(miss)} pairs!")
    M_15, _, _ = cache.build_matrix(shas_15, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    cells_15 = cache.build_cells_map(shas_15, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)

    # FIXED Farming-Anchored Blended Dual: eligible_mask = farming_mains_only
    elig_farming = [nm in S3_WAVE_A_FARMING_MAINS for nm in names_15]
    capped = solve_capped_anchored_train_meta(
        M_15,
        names_15,
        elig_farming,
        dual_weight=0.50,
        qre_tau=0.14,
        single_cap=0.22,
        min_floor=0.015,
        explicit_floors=S3_WAVE_A_FLOORS,
    )

    # Enforce per-opponent cap: exp_r17a_cross <= 0.15 via exact bounded-simplex projection
    raw_blend = np.asarray(capped["raw_blend_weights"], dtype=np.float64)
    lo = np.array([max(0.015, S3_WAVE_A_FLOORS.get(nm, 0.0)) for nm in names_15], dtype=np.float64)
    hi = np.full((len(names_15),), 0.22, dtype=np.float64)
    hi[names_15.index("exp_r17a_cross")] = 0.15
    w_final = project_bounded_simplex(raw_blend, lo, hi)
    w_by_name = {nm: float(w) for nm, w in zip(names_15, w_final.tolist())}
    eff_sup = float(1.0 / np.sum(np.square(w_final)))

    # HARD ASSERTS mandated by Stage-3 design
    assert w_by_name["exp_farm2_cross"] >= 0.18 - 1e-6, f"exp_farm2_cross weight {w_by_name['exp_farm2_cross']} < 0.18!"
    assert w_by_name["exp_farm2_self"] >= 0.10 - 1e-6, f"exp_farm2_self weight {w_by_name['exp_farm2_self']} < 0.10!"
    assert w_by_name["exp_r17a_cross"] <= 0.15 + 1e-6, f"exp_r17a_cross weight {w_by_name['exp_r17a_cross']} > 0.15!"
    assert abs(float(w_final.sum()) - 1.0) < 1e-6, f"Weights sum={w_final.sum()}"

    out_meta = LOG_ROOT / "stage3_wave_a_train_meta.json"
    export_v5_payoff_json(
        out_meta,
        names_15,
        w_final,
        M_15,
        meta={
            "phase": "offside_farm_stage3_wave_a_train_meta",
            "sim_hash": sim_hash,
            "mask_version": V5_MASK_VERSION,
            "games_per_pair": H2H_GAMES,
            "solver": "farming_anchored_blended_dual_bounded_simplex",
            "eligible_farming_mains": list(S3_WAVE_A_FARMING_MAINS),
            "paths": {m["name"]: m["league_path"] for m in pop_15},
            "roles": {m["name"]: m["role"] for m in pop_15},
            "cells": cells_15,
            "dual_weight": 0.50,
            "qre_tau": 0.14,
            "single_cap": 0.22,
            "exp_r17a_cross_cap": 0.15,
            "min_floor": 0.015,
            "explicit_floors": S3_WAVE_A_FLOORS,
            "eff_support": round(eff_sup, 4),
            "raw_blend_weights": {nm: round(float(v), 5) for nm, v in zip(names_15, raw_blend.tolist())},
        },
    )
    _log(
        f"[Stage3 Wave-A Train Meta] VERIFIED ASSERTS | eff_support={eff_sup:.2f} | "
        + ", ".join(f"{nm}={100.0 * w_by_name[nm]:.2f}%" for nm in names_15)
    )
    return out_meta, pop_15


def _select_wave_a_anchor(foundation_info: Mapping[str, Any]) -> Tuple[Path, str]:
    best_f_ckpt = Path(str(foundation_info["best_foundation_ckpt"]))
    best_f_m20 = float(foundation_info["best_foundation_max20"])
    if best_f_m20 >= 1.60:
        return best_f_ckpt, f"foundation_u{foundation_info['best_foundation_u']} (Max20={best_f_m20:.2f})"
    return SEED_V3_CKPT, f"v5_farm_seed_v3 (foundation Max20={best_f_m20:.2f} < 1.60)"


def run_step_3_2b_macro(sim_hash: str) -> Dict[str, Any]:
    tag = "step_3_2b_farm_s3_macro"
    if _is_done(tag) and (MACRO_SAVE_DIR / "ckpt_u1200.pt").is_file():
        _log("[Step 3.2B Main 1] farm_s3_macro already completed; loading summary.")
        return _read_json(_done_path(tag))

    _log("=== STEP 3.2B MAIN 1: farm_s3_macro (1200u, T=256, mode=34, KLA 0.035->0@U700, 500u Pure-RL Tail) ===")
    f_info = _read_json(_done_path("step_3_2a_foundation"))
    init_ckpt = Path(str(f_info["best_foundation_ckpt"]))
    kla_ckpt, kla_label = _select_wave_a_anchor(f_info)
    meta_json, _ = _build_stage3_wave_a_league_and_meta(sim_hash)
    _log(f"[farm_s3_macro] init={init_ckpt.name} | kl_anchor={kla_label}")

    if not (MACRO_SAVE_DIR / "ckpt_u1200.pt").is_file():
        log_file = LOG_ROOT / "farm_s3_macro.log"
        dt = _run_cmd(
            [
                PY_EXE, "rl/train_v5.py",
                "--map-paths", OFFSIDE_MAP,
                "--map-summary-dim", "48",
                "--init-ckpt", str(init_ckpt),
                "--save-dir", str(MACRO_SAVE_DIR),
                "--run-name", "farm_s3_macro",
                "--league-dir", str(LEAGUE_S3_WAVE_A_DIR),
                "--league-frac", "0.80",
                "--pfsp-mode", "nash",
                "--payoff-json", str(meta_json),
                "--pfsp-k-sim", "6",
                "--pfsp-switch-every", "3",
                "--no-dual-selfplay",
                "--v4-league-dir", V4_SPARRING_DIR,
                "--v4-league-frac", "0.0625",
                "--v4-allow-hash-mismatch",
                "--mode", "34",
                "--shaping", "0.0",
                "--sim2real",
                "--search-every", "0",
                "--wait1-only",
                "--disable-reserve",
                "--allow-hash-mismatch",
                "--num-envs", "512",
                "--rollout-steps", "256",
                "--updates", "1200",
                "--ppo-epochs", "2",
                "--minibatches", "8",
                "--critic-warmup-updates", "40",
                "--lr", "1.0e-4",
                "--lr-end", "3.5e-5",
                "--critic-lr", "3e-4",
                "--ent-coef", "0.0025",
                "--ent-coef-end", "0.0005",
                "--sub-ent-mult", "0.05",
                "--clip-coef", "0.15",
                "--target-kl", "0.015",
                "--gamma", "1.0",
                "--gae-lambda", "0.998",
                "--kl-anchor-ckpt", str(kla_ckpt),
                "--kl-anchor-coef", "0.035",
                "--kl-anchor-coef-end", "0.0",
                "--kl-anchor-anneal-end", "700",
                "--kl-anchor-max-round", "14",
                "--kl-anchor-nonwait-mult", "6.0",
                "--fork-archive", FORK_ARCHIVE_TRAIN,
                "--fork-prob", "0.30",
                "--fork-prob-end", "0.15",
                "--fork-anneal-start", "200",
                "--fork-anneal-end", "900",
                "--fork-schedule", "linear",
                "--fork-include-bots",
                "--fork-burnin", "12",
                "--log-every", "10",
                "--save-every", "50",
                "--seed", "3201",
                "--log-file", str(log_file),
            ],
            desc="Step 3.2B Main 1 Train farm_s3_macro (1200u, T=256, mode=34)",
        )
    else:
        dt = 0.0
        _log("[Step 3.2B Main 1] ckpt_u1200.pt already exists; running any missing probes.")

    exp_farm2_cross_pt = S2_CKPT_ROOT / "exp_farm2_cross" / "latest.pt"
    probes: Dict[str, Any] = {}
    for u in (200, 400, 700, 950, 1200):
        ck = MACRO_SAVE_DIR / f"ckpt_u{u}.pt"
        rep = eval_offside_suite(ck, "fast", f"farm_s3_macro_u{u:04d}_fast")
        fs = _extract_fast_summary(rep)
        h2h_x = eval_probe_h2h_100g(
            ck, exp_farm2_cross_pt,
            opp_label="exp_farm2_cross",
            out_stem=f"farm_s3_macro_u{u:04d}_vs_exp_farm2_cross_100g",
            sim_hash=sim_hash,
            seed=36200 + u,
        )
        m5d = eval_m5d_bot_forks(
            ck,
            bot_mode=BOT_MODE_DFA_REF,
            bot_label="DfaRef",
            n_games=100,
            out_stem=f"farm_s3_macro_u{u:04d}_m5d_dfaref_100g",
            seed=35300 + u,
        )
        probes[f"u{u}"] = {
            **fs,
            "vs_exp_farm2_cross_wr": float(h2h_x["wr_pct"]),
            "vs_exp_farm2_cross_wdl": h2h_x["wdl"],
            "m5d_dfaref_wr": float(m5d["wr_pct"]),
            "m5d_gz_per_g": float(m5d["telemetry"]["gz_per_g"]),
            "m5d_smfc_per_g": float(m5d["telemetry"]["smfc_per_g"]),
            "m5d_peak_30": m5d["telemetry"]["peak_30_plus_r18"],
            "m5d_peak_42": m5d["telemetry"]["peak_42_brf_r22"],
            "m5d_net_brf": float(m5d["telemetry"]["net_new_42_brf"]),
        }
        ps = probes[f"u{u}"]
        _log(
            f"[farm_s3_macro U{u}] Fast={ps['fast_passed']}/{ps['fast_total']} | "
            f"EF={ps['early_farm_pct']:.1f}% Max20={ps['max_20_plus']:.2f} Conv={ps['conv_ratio']:.3f} "
            f"1st20={ps['first_20_r']:.2f}R | DfaRef={ps['dfa_ref_wr']:.1f}% R13={ps['r13_pun_wr']:.1f}% | "
            f"M4={ps['m4_mean_wr']:.1f}% (F={ps['m4_farmed_wr']:.1f}%, {ps['m4_farmed_rate']:.0f}%) | "
            f"vs_expF2X={ps['vs_exp_farm2_cross_wr']:.1f}% | "
            f"M5={ps['m5_randlock_wr']:.1f}% M5d={ps['m5d_dfaref_wr']:.1f}% (GZ={ps['m5d_gz_per_g']:.2f})"
        )

    info = {
        "sim_hash": sim_hash,
        "init_ckpt": str(init_ckpt),
        "kl_anchor_ckpt": str(kla_ckpt),
        "kl_anchor_label": kla_label,
        "train_meta_json": str(meta_json),
        "train_elapsed_s": round(dt, 1),
        "final_ckpt": str(MACRO_SAVE_DIR / "ckpt_u1200.pt"),
        "probes": probes,
    }
    _mark_done(tag, info)
    return info


def run_step_3_2b_combat(sim_hash: str) -> Dict[str, Any]:
    tag = "step_3_2b_farm_s3_combat"
    if _is_done(tag) and (COMBAT_SAVE_DIR / "ckpt_u1100.pt").is_file():
        _log("[Step 3.2B Main 2] farm_s3_combat already completed; loading summary.")
        return _read_json(_done_path(tag))

    _log("=== STEP 3.2B MAIN 2: farm_s3_combat (1100u, T=256, mode=30, KLA 0.030->0@U600, 500u Pure-RL Tail) ===")
    f_info = _read_json(_done_path("step_3_2a_foundation"))
    init_ckpt = Path(str(f_info["best_foundation_ckpt"]))
    kla_ckpt, kla_label = _select_wave_a_anchor(f_info)
    meta_json, _ = _build_stage3_wave_a_league_and_meta(sim_hash)
    _log(f"[farm_s3_combat] init={init_ckpt.name} | kl_anchor={kla_label}")

    if not (COMBAT_SAVE_DIR / "ckpt_u1100.pt").is_file():
        log_file = LOG_ROOT / "farm_s3_combat.log"
        dt = _run_cmd(
            [
                PY_EXE, "rl/train_v5.py",
                "--map-paths", OFFSIDE_MAP,
                "--map-summary-dim", "48",
                "--init-ckpt", str(init_ckpt),
                "--save-dir", str(COMBAT_SAVE_DIR),
                "--run-name", "farm_s3_combat",
                "--league-dir", str(LEAGUE_S3_WAVE_A_DIR),
                "--league-frac", "0.82",
                "--pfsp-mode", "nash",
                "--payoff-json", str(meta_json),
                "--pfsp-k-sim", "6",
                "--pfsp-switch-every", "3",
                "--no-dual-selfplay",
                "--v4-league-dir", V4_SPARRING_DIR,
                "--v4-league-frac", "0.0625",
                "--v4-allow-hash-mismatch",
                "--mode", "30",
                "--shaping", "0.0",
                "--sim2real",
                "--search-every", "0",
                "--wait1-only",
                "--disable-reserve",
                "--allow-hash-mismatch",
                "--num-envs", "512",
                "--rollout-steps", "256",
                "--updates", "1100",
                "--ppo-epochs", "2",
                "--minibatches", "8",
                "--critic-warmup-updates", "40",
                "--lr", "1.0e-4",
                "--lr-end", "3.5e-5",
                "--critic-lr", "3e-4",
                "--ent-coef", "0.0025",
                "--ent-coef-end", "0.0005",
                "--sub-ent-mult", "0.05",
                "--clip-coef", "0.15",
                "--target-kl", "0.015",
                "--gamma", "1.0",
                "--gae-lambda", "0.998",
                "--kl-anchor-ckpt", str(kla_ckpt),
                "--kl-anchor-coef", "0.030",
                "--kl-anchor-coef-end", "0.0",
                "--kl-anchor-anneal-end", "600",
                "--kl-anchor-max-round", "12",
                "--kl-anchor-nonwait-mult", "6.0",
                "--fork-archive", FORK_ARCHIVE_TRAIN,
                "--fork-prob", "0.25",
                "--fork-prob-end", "0.15",
                "--fork-anneal-start", "200",
                "--fork-anneal-end", "800",
                "--fork-schedule", "linear",
                "--fork-include-bots",
                "--fork-burnin", "12",
                "--log-every", "10",
                "--save-every", "50",
                "--seed", "3302",
                "--log-file", str(log_file),
            ],
            desc="Step 3.2B Main 2 Train farm_s3_combat (1100u, T=256, mode=30)",
        )
    else:
        dt = 0.0
        _log("[Step 3.2B Main 2] ckpt_u1100.pt already exists; running any missing probes.")

    exp_farm2_cross_pt = S2_CKPT_ROOT / "exp_farm2_cross" / "latest.pt"
    probes: Dict[str, Any] = {}
    for u in (200, 400, 600, 850, 1100):
        ck = COMBAT_SAVE_DIR / f"ckpt_u{u}.pt"
        rep = eval_offside_suite(ck, "fast", f"farm_s3_combat_u{u:04d}_fast")
        fs = _extract_fast_summary(rep)
        h2h_x = eval_probe_h2h_100g(
            ck, exp_farm2_cross_pt,
            opp_label="exp_farm2_cross",
            out_stem=f"farm_s3_combat_u{u:04d}_vs_exp_farm2_cross_100g",
            sim_hash=sim_hash,
            seed=36300 + u,
        )
        m5d = eval_m5d_bot_forks(
            ck,
            bot_mode=BOT_MODE_DFA_REF,
            bot_label="DfaRef",
            n_games=100,
            out_stem=f"farm_s3_combat_u{u:04d}_m5d_dfaref_100g",
            seed=35400 + u,
        )
        probes[f"u{u}"] = {
            **fs,
            "vs_exp_farm2_cross_wr": float(h2h_x["wr_pct"]),
            "vs_exp_farm2_cross_wdl": h2h_x["wdl"],
            "m5d_dfaref_wr": float(m5d["wr_pct"]),
            "m5d_gz_per_g": float(m5d["telemetry"]["gz_per_g"]),
            "m5d_smfc_per_g": float(m5d["telemetry"]["smfc_per_g"]),
            "m5d_peak_30": m5d["telemetry"]["peak_30_plus_r18"],
            "m5d_peak_42": m5d["telemetry"]["peak_42_brf_r22"],
            "m5d_net_brf": float(m5d["telemetry"]["net_new_42_brf"]),
        }
        ps = probes[f"u{u}"]
        _log(
            f"[farm_s3_combat U{u}] Fast={ps['fast_passed']}/{ps['fast_total']} | "
            f"EF={ps['early_farm_pct']:.1f}% Max20={ps['max_20_plus']:.2f} Conv={ps['conv_ratio']:.3f} "
            f"1st20={ps['first_20_r']:.2f}R | DfaRef={ps['dfa_ref_wr']:.1f}% R13={ps['r13_pun_wr']:.1f}% | "
            f"M4={ps['m4_mean_wr']:.1f}% (F={ps['m4_farmed_wr']:.1f}%, {ps['m4_farmed_rate']:.0f}%) | "
            f"vs_expF2X={ps['vs_exp_farm2_cross_wr']:.1f}% | "
            f"M5={ps['m5_randlock_wr']:.1f}% M5d={ps['m5d_dfaref_wr']:.1f}% (GZ={ps['m5d_gz_per_g']:.2f})"
        )

    info = {
        "sim_hash": sim_hash,
        "init_ckpt": str(init_ckpt),
        "kl_anchor_ckpt": str(kla_ckpt),
        "kl_anchor_label": kla_label,
        "train_meta_json": str(meta_json),
        "train_elapsed_s": round(dt, 1),
        "final_ckpt": str(COMBAT_SAVE_DIR / "ckpt_u1100.pt"),
        "probes": probes,
    }
    _mark_done(tag, info)
    return info


# =============================================================================
# Step 3.3 Part 1 & 2 — Full M1-M5 + M5d Audits & 17x17 Offside Exact LP
# =============================================================================

def run_step_3_3_audit(sim_hash: str) -> Dict[str, Any]:
    tag = "step_3_3_audit_17x17"
    if _is_done(tag):
        _log("[Step 3.3 Audit] Already completed; loading summary.")
        return _read_json(_done_path(tag))

    _log("=== STEP 3.3 PART 1 & 2: Official Full M1-M5 + M5d (200g) Audits + 17x17 Offside Exact LP ===")
    m1_info = _read_json(_done_path("step_3_2b_farm_s3_macro"))
    m2_info = _read_json(_done_path("step_3_2b_farm_s3_combat"))

    macro_final = MACRO_SAVE_DIR / "ckpt_u1200.pt"
    combat_final = COMBAT_SAVE_DIR / "ckpt_u1100.pt"

    rep_macro = eval_offside_suite(macro_final, "full", "farm_s3_macro_u1200_full")
    rep_combat = eval_offside_suite(combat_final, "full", "farm_s3_combat_u1100_full")

    # M5d 200g stress audits vs DfaRef (mode=26) and Grandmaster (mode=21)
    m5d_full: Dict[str, Any] = {}
    for label, ck, s_off in (("farm_s3_macro", macro_final, 0), ("farm_s3_combat", combat_final, 200)):
        m5d_full[label] = {
            "dfaref_200g": eval_m5d_bot_forks(
                ck, bot_mode=BOT_MODE_DFA_REF, bot_label="DfaRef", n_games=200,
                out_stem=f"{label}_m5d_dfaref_200g", seed=35500 + s_off,
            ),
            "grandmaster_200g": eval_m5d_bot_forks(
                ck, bot_mode=BOT_MODE_GRANDMASTER, bot_label="Grandmaster", n_games=200,
                out_stem=f"{label}_m5d_gm_200g", seed=35600 + s_off,
            ),
        }

    # Conditional KLA=0 boundary full audit ONLY if pure-RL tail drifted >20% on Max 2-0+
    extra_audits: Dict[str, str] = {}
    m1_700 = float(m1_info["probes"]["u700"]["max_20_plus"])
    m1_1200 = float(m1_info["probes"]["u1200"]["max_20_plus"])
    if m1_700 > 1e-6 and ((m1_700 - m1_1200) / m1_700) > 0.20:
        _log(f"[Tail Drift >20%] farm_s3_macro Max 2-0+ drifted {m1_700:.2f} -> {m1_1200:.2f}; auditing u700 full!")
        eval_offside_suite(MACRO_SAVE_DIR / "ckpt_u700.pt", "full", "farm_s3_macro_u0700_full")
        extra_audits["farm_s3_macro_u700"] = str(LOG_ROOT / "farm_s3_macro_u0700_full.json")

    m2_600 = float(m2_info["probes"]["u600"]["max_20_plus"])
    m2_1100 = float(m2_info["probes"]["u1100"]["max_20_plus"])
    if m2_600 > 1e-6 and ((m2_600 - m2_1100) / m2_600) > 0.20:
        _log(f"[Tail Drift >20%] farm_s3_combat Max 2-0+ drifted {m2_600:.2f} -> {m2_1100:.2f}; auditing u600 full!")
        eval_offside_suite(COMBAT_SAVE_DIR / "ckpt_u600.pt", "full", "farm_s3_combat_u0600_full")
        extra_audits["farm_s3_combat_u600"] = str(LOG_ROOT / "farm_s3_combat_u0600_full.json")

    # Assemble 17-member population (10 M4 + 5 S2 + 2 S3 Wave-A)
    cache = PayoffMatrixCache(PAYOFF_CACHE_PATH)
    pop_17: List[Dict[str, Any]] = []
    for m in S2_15_MEMBERS:
        p = Path(m["src"])
        pop_17.append({
            "name": m["name"],
            "role": m["role"],
            "path": str(p.resolve()),
            "sha256": sha256_file(p),
        })
    _import_s2_15x15_cache(pop_17, cache, sim_hash)
    m4_shas = {m["name"]: m["sha256"] for m in pop_17[:10]}

    macro_sha = sha256_file(macro_final)
    combat_sha = sha256_file(combat_final)
    _import_m4_from_full_eval(macro_sha, LOG_ROOT / "farm_s3_macro_u1200_full.json", m4_shas, cache, sim_hash)
    _import_m4_from_full_eval(combat_sha, LOG_ROOT / "farm_s3_combat_u1100_full.json", m4_shas, cache, sim_hash)

    pop_17.append({"name": "farm_s3_macro", "role": "main", "path": str(macro_final.resolve()), "sha256": macro_sha})
    pop_17.append({"name": "farm_s3_combat", "role": "main", "path": str(combat_final.resolve()), "sha256": combat_sha})

    # Evaluate the 11 missing 400g pairs (2 S3 mains vs 5 S2 members + each other)
    _eval_missing_h2h_pairs_gpu(pop_17, cache, sim_hash, tag_prefix="wave_a_17x17", seed_base=330000)

    lp17 = _solve_and_export_lp(pop_17, cache, sim_hash, LOG_ROOT / "payoff_17x17_lp.json", "offside_farm_s3_17x17_lp")

    def _main_rank(rep: Mapping[str, Any]) -> Tuple[int, float, float]:
        t1 = int(rep["gates"]["tier1_pass"]["passed_count"])
        m4_wr = float(rep["modules"]["m4_v5_gauntlet"]["mean_score_pct"])
        f_wr = rep["modules"]["m4_v5_gauntlet"]["pooled_farmed_vs_zero_farm"]["farmed"]["wr_pct"]
        return (t1, m4_wr, float(f_wr) if f_wr is not None else 0.0)

    best_name = "farm_s3_macro" if _main_rank(rep_macro) >= _main_rank(rep_combat) else "farm_s3_combat"
    info = {
        "sim_hash": sim_hash,
        "pop_17": pop_17,
        "farm_s3_macro_tier1": f"{rep_macro['gates']['tier1_pass']['passed_count']}/{rep_macro['gates']['tier1_pass']['total_count']}",
        "farm_s3_macro_tier2": f"{rep_macro['gates']['tier2_stretch']['passed_count']}/{rep_macro['gates']['tier2_stretch']['total_count']}",
        "farm_s3_macro_m4_wr": float(rep_macro["modules"]["m4_v5_gauntlet"]["mean_score_pct"]),
        "farm_s3_macro_max20": float(rep_macro["modules"]["m1_farming_telemetry"]["pooled_full_games"]["max_20_plus"]),
        "farm_s3_macro_ef": float(rep_macro["modules"]["m1_farming_telemetry"]["pooled_full_games"]["early_farm_pct"]),
        "farm_s3_combat_tier1": f"{rep_combat['gates']['tier1_pass']['passed_count']}/{rep_combat['gates']['tier1_pass']['total_count']}",
        "farm_s3_combat_tier2": f"{rep_combat['gates']['tier2_stretch']['passed_count']}/{rep_combat['gates']['tier2_stretch']['total_count']}",
        "farm_s3_combat_m4_wr": float(rep_combat["modules"]["m4_v5_gauntlet"]["mean_score_pct"]),
        "farm_s3_combat_max20": float(rep_combat["modules"]["m1_farming_telemetry"]["pooled_full_games"]["max_20_plus"]),
        "farm_s3_combat_ef": float(rep_combat["modules"]["m1_farming_telemetry"]["pooled_full_games"]["early_farm_pct"]),
        "best_wave_a_main": best_name,
        "extra_boundary_audits": extra_audits,
        "m5d_full": {
            k: {
                bk: {
                    "wdl": bv["wdl"],
                    "wr_pct": bv["wr_pct"],
                    "paired_ci95_pct": bv["paired_ci95_pct"],
                    "seat_skew_pp": bv["seat_skew_pp"],
                    "gz_per_g": bv["telemetry"]["gz_per_g"],
                    "smfc_per_g": bv["telemetry"]["smfc_per_g"],
                    "peak_30_r18": bv["telemetry"]["peak_30_plus_r18"],
                    "peak_42_r22": bv["telemetry"]["peak_42_brf_r22"],
                    "net_brf": bv["telemetry"]["net_new_42_brf"],
                }
                for bk, bv in v.items()
            }
            for k, v in m5d_full.items()
        },
        "lp_17x17": lp17,
    }
    _mark_done(tag, info)
    return info


# =============================================================================
# Step 3.3 Part 3 — M6 Fresh 85.2M Dual-Basin Exploiters + 19x19 Exact LP
# =============================================================================

def run_step_3_3_m6(sim_hash: str) -> Dict[str, Any]:
    tag = "step_3_3_m6_19x19"
    if _is_done(tag):
        _log("[Step 3.3 M6] Already completed; loading summary.")
        return _read_json(_done_path(tag))

    _log("=== STEP 3.3 PART 3: M6 Fresh 85.2M (650u) Dual-Basin Exploiters + 19x19 Exact LP ===")
    aud = _read_json(_done_path("step_3_3_audit_17x17"))
    pop_17: List[Dict[str, Any]] = list(aud["pop_17"])
    best_wave_a = str(aud["best_wave_a_main"])

    cache = PayoffMatrixCache(PAYOFF_CACHE_PATH)

    # 1. Build 2-member M6 target league & symmetric Nash JSON over ONLY {farm_s3_macro, farm_s3_combat}
    if M6_TARGET_LEAGUE_DIR.exists():
        shutil.rmtree(M6_TARGET_LEAGUE_DIR)
    M6_TARGET_LEAGUE_DIR.mkdir(parents=True, exist_ok=True)
    m6_targets = [m for m in pop_17 if m["name"] in ("farm_s3_macro", "farm_s3_combat")]
    for m in m6_targets:
        dst = M6_TARGET_LEAGUE_DIR / f"{m['name']}.pt"
        _copy_if_changed(Path(m["path"]), dst)
        m["league_path"] = dst.as_posix()

    t_names = [m["name"] for m in m6_targets]
    t_shas = [m["sha256"] for m in m6_targets]
    M_2, _, _ = cache.build_matrix(t_shas, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    nash_2 = solve_symmetric_nash(M_2, n_boot=0)
    cells_2 = cache.build_cells_map(t_shas, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    m6_target_json = LOG_ROOT / "m6_target_nash.json"
    export_v5_payoff_json(
        m6_target_json,
        t_names,
        nash_2.weights,
        M_2,
        meta={
            "phase": "offside_farm_s3_m6_target_nash",
            "sim_hash": sim_hash,
            "mask_version": V5_MASK_VERSION,
            "games_per_pair": H2H_GAMES,
            "solver": nash_2.solver,
            "paths": {m["name"]: m["league_path"] for m in m6_targets},
            "roles": {m["name"]: "main" for m in m6_targets},
            "cells": cells_2,
        },
    )
    nash_w_map = {t_names[0]: float(nash_2.weights[0]), t_names[1]: float(nash_2.weights[1])}
    _log(
        f"[M6 Target Nash] {t_names[0]}={100.0*nash_2.weights[0]:.2f}%, "
        f"{t_names[1]}={100.0*nash_2.weights[1]:.2f}% (H2H {t_names[0]} vs {t_names[1]} = {100.0*M_2[0,1]:.2f}%)"
    )

    # Pick cross-basin init = strongest anti-farm attacker vs S3 Wave-A Nash from {exp_farm2_cross, exp_r17a_cross}
    cand_scores: Dict[str, float] = {}
    for cname in ("exp_farm2_cross", "exp_r17a_cross"):
        c_sha = next(m["sha256"] for m in pop_17 if m["name"] == cname)
        ev = 0.0
        for tm in m6_targets:
            rec = cache.get(c_sha, tm["sha256"], sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
            assert rec is not None
            ev += nash_w_map[tm["name"]] * float(rec["score"])
        cand_scores[cname] = ev
    cross_init_name = max(cand_scores.keys(), key=lambda k: cand_scores[k])
    cross_init_path = next(m["path"] for m in pop_17 if m["name"] == cross_init_name)
    _log(
        f"[M6 Cross-Basin Init] WR vs S3 Wave-A Nash: "
        f"exp_farm2_cross={100.0*cand_scores['exp_farm2_cross']:.2f}%, "
        f"exp_r17a_cross={100.0*cand_scores['exp_r17a_cross']:.2f}% -> selected {cross_init_name}"
    )

    best_wave_a_path = str((MACRO_SAVE_DIR / "ckpt_u1200.pt") if best_wave_a == "farm_s3_macro" else (COMBAT_SAVE_DIR / "ckpt_u1100.pt"))
    exp_specs = [
        {"name": "exp_farm3_self",  "init_ckpt": best_wave_a_path, "init_from": best_wave_a, "seed": 3401},
        {"name": "exp_farm3_cross", "init_ckpt": cross_init_path,  "init_from": cross_init_name, "seed": 3402},
    ]

    exp_train_info: Dict[str, Any] = {}
    for es in exp_specs:
        ename = es["name"]
        save_dir = CKPT_ROOT / ename
        latest_pt = save_dir / "latest.pt"
        log_file = LOG_ROOT / f"{ename}.log"
        e_tag = f"m6_train_{ename}"
        if _is_done(e_tag) and latest_pt.is_file():
            _log(f"[M6] {ename} already trained; skipping.")
            exp_train_info[ename] = _read_json(_done_path(e_tag))
            continue

        dt = _run_cmd(
            [
                PY_EXE, "rl/train_v5.py",
                "--map-paths", OFFSIDE_MAP,
                "--map-summary-dim", "48",
                "--init-ckpt", es["init_ckpt"],
                "--save-dir", str(save_dir),
                "--run-name", ename,
                "--league-dir", str(M6_TARGET_LEAGUE_DIR),
                "--league-frac", "1.0",
                "--pfsp-mode", "nash",
                "--payoff-json", str(m6_target_json),
                "--pfsp-k-sim", "2",
                "--pfsp-switch-every", "3",
                "--no-dual-selfplay",
                "--mode", "0",
                "--shaping", "0.0",
                "--kl-anchor-coef", "0.0",
                "--sim2real",
                "--search-every", "0",
                "--wait1-only",
                "--disable-reserve",
                "--allow-hash-mismatch",
                "--num-envs", "512",
                "--rollout-steps", "256",
                "--updates", "650",
                "--ppo-epochs", "2",
                "--minibatches", "8",
                "--critic-warmup-updates", "15",
                "--lr", "2.0e-4",
                "--lr-end", "3.0e-5",
                "--critic-lr", "5e-4",
                "--actor-adam-eps", "1e-7",
                "--ent-coef", "0.004",
                "--ent-coef-end", "0.0005",
                "--sub-ent-mult", "0.05",
                "--clip-coef", "0.15",
                "--target-kl", "0.02",
                "--gamma", "1.0",
                "--gae-lambda", "0.995",
                "--log-every", "10",
                "--save-every", "100",
                "--seed", str(es["seed"]),
                "--log-file", str(log_file),
            ],
            desc=f"M6 Train 85.2M (650u) Exploiter {ename} (init={es['init_from']})",
        )
        hyg = check_exploiter_hygiene(log_file, skip_warmup_updates=15)
        e_info = {
            "name": ename,
            "init_from": es["init_from"],
            "seed": es["seed"],
            "train_elapsed_s": round(dt, 1),
            "latest_pt": str(latest_pt.resolve()),
            "sha256": sha256_file(latest_pt),
            "hygiene": hyg,
        }
        _mark_done(e_tag, e_info)
        exp_train_info[ename] = e_info
        _log(
            f"[M6 DONE] {ename}: healthy={hyg['healthy']} u100={hyg['u100_wr_pct']}% "
            f"peak={hyg['peak_wr_pct']}%@U{hyg['peak_wr_upd']} final={hyg['final_wr_pct']}%"
        )

    # 3. Assemble 19-member population & evaluate all missing 400g pairs (35 new pairs)
    pop_19: List[Dict[str, Any]] = [dict(m) for m in pop_17]
    for es in exp_specs:
        ename = es["name"]
        e_pt = CKPT_ROOT / ename / "latest.pt"
        pop_19.append({
            "name": ename,
            "role": "exploiter",
            "path": str(e_pt.resolve()),
            "sha256": sha256_file(e_pt),
        })

    _eval_missing_h2h_pairs_gpu(pop_19, cache, sim_hash, tag_prefix="m6_19x19", seed_base=331000)

    # 4. Exact M6 mixture exploitability vs {farm_s3_macro, farm_s3_combat}
    m6_mix_results: Dict[str, Any] = {}
    for es in exp_specs:
        ename = es["name"]
        e_sha = sha256_file(CKPT_ROOT / ename / "latest.pt")
        per_scores: Dict[str, float] = {}
        per_wdl: Dict[str, Tuple[int, int, int]] = {}
        seed_scores: Dict[str, List[float]] = {}
        has_all_seeds = True
        for tm in m6_targets:
            rec = cache.get(e_sha, tm["sha256"], sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
            assert rec is not None
            per_scores[tm["name"]] = float(rec["score"])
            per_wdl[tm["name"]] = (int(rec["w"]), int(rec["d"]), int(rec["l"]))
            if rec.get("seed_scores"):
                seed_scores[tm["name"]] = [float(x) for x in rec["seed_scores"]]
            else:
                has_all_seeds = False
        ev_mix = evaluate_exploiter_vs_nash_mixture(
            per_scores,
            nash_w_map,
            seed_scores_by_member=(seed_scores if has_all_seeds else None),
            member_wdl=per_wdl,
            n_boot=5000,
            seed=33199,
        )
        m6_mix_results[ename] = ev_mix
        _log(
            f"[M6 Mixture vs S3 Wave-A] {ename}: mix_wr={ev_mix['mixture_wr_pct']:.2f}% "
            f"CI95=[{ev_mix['ci_lo_pct']:.1f},{ev_mix['ci_hi_pct']:.1f}]% | "
            f"per_member={ {k: v['wr_pct'] for k, v in ev_mix['per_member'].items()} }"
        )

    # 5. Solve 19x19 Offside Exact LP
    lp19 = _solve_and_export_lp(pop_19, cache, sim_hash, LOG_ROOT / "payoff_19x19_lp.json", "offside_farm_s3_19x19_lp")

    max_m6_mix = max(float(v["mixture_wr_pct"]) for v in m6_mix_results.values())
    max_m6_any = max(
        float(pm["wr_pct"])
        for v in m6_mix_results.values()
        for pm in v["per_member"].values()
    )
    best_t1 = max(
        int(str(aud["farm_s3_macro_tier1"]).split("/")[0]),
        int(str(aud["farm_s3_combat_tier1"]).split("/")[0]),
    )
    trigger_wave_b = bool((max_m6_mix > 55.0) or (best_t1 < 18))

    info = {
        "sim_hash": sim_hash,
        "pop_19": pop_19,
        "m6_target_nash": nash_w_map,
        "cross_init_scores_pct": {k: round(100.0 * v, 2) for k, v in cand_scores.items()},
        "exp_train_info": exp_train_info,
        "m6_mixture_results": m6_mix_results,
        "lp_19x19": lp19,
        "max_m6_mix_wr_pct": max_m6_mix,
        "max_m6_any_member_wr_pct": max_m6_any,
        "best_wave_a_tier1_passed": best_t1,
        "trigger_wave_b": trigger_wave_b,
    }
    _log(
        f"[Step 3.3 M6 VERDICT] max_m6_mix={max_m6_mix:.2f}%, max_m6_any={max_m6_any:.2f}%, "
        f"best_S3_WaveA_T1={best_t1}/20 -> trigger_wave_b={trigger_wave_b}"
    )
    _mark_done(tag, info)
    return info


# =============================================================================
# Step 3.3 Part 4 — Conditional Wave-B Counter-Farm Main (`farm_s3_wB`)
# =============================================================================

def run_step_3_3_wave_b(sim_hash: str, *, force: bool = False) -> Dict[str, Any]:
    tag = "step_3_3_wave_b_20x20"
    if _is_done(tag):
        _log("[Step 3.3 Wave-B] Already completed; loading summary.")
        return _read_json(_done_path(tag))

    m6_info = _read_json(_done_path("step_3_3_m6_19x19"))
    aud = _read_json(_done_path("step_3_3_audit_17x17"))
    f_info = _read_json(_done_path("step_3_2a_foundation"))
    if not force and not bool(m6_info.get("trigger_wave_b", False)):
        _log("[Step 3.3 Wave-B] Trigger condition NOT met (M6 <= 55% AND S3 Wave-A >= 18/20 Tier-1); skipping Wave-B.")
        info = {"skipped": True, "reason": "trigger_not_met"}
        _mark_done(tag, info)
        return info

    _log("=== STEP 3.3 PART 4: Conditional Wave-B Counter-Farm Main farm_s3_wB (1000u, T=256, mode=30, 500u Pure-RL Tail) ===")
    pop_19: List[Dict[str, Any]] = [dict(m) for m in m6_info["pop_19"]]
    cache = PayoffMatrixCache(PAYOFF_CACHE_PATH)

    # 1. Populate 19-member league_s3_wave_b/
    if LEAGUE_S3_WAVE_B_DIR.exists():
        shutil.rmtree(LEAGUE_S3_WAVE_B_DIR)
    LEAGUE_S3_WAVE_B_DIR.mkdir(parents=True, exist_ok=True)
    for m in pop_19:
        dst = LEAGUE_S3_WAVE_B_DIR / f"{m['name']}.pt"
        _copy_if_changed(Path(m["path"]), dst)
        m["league_path"] = dst.as_posix()

    names_19 = [m["name"] for m in pop_19]
    shas_19 = [m["sha256"] for m in pop_19]
    miss19 = cache.missing_pairs(shas_19, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    if miss19:
        raise RuntimeError(f"Wave-B 19x19 matrix missing {len(miss19)} pairs!")
    M_19, _, _ = cache.build_matrix(shas_19, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)

    # FIXED Farming-Only Dual: eligible_mask = {farm_s3_macro, farm_s3_combat}
    elig_s3 = [nm in ("farm_s3_macro", "farm_s3_combat") for nm in names_19]
    capped_wb = solve_capped_anchored_train_meta(
        M_19,
        names_19,
        elig_s3,
        dual_weight=0.50,
        qre_tau=0.14,
        single_cap=0.24,
        min_floor=0.01,
        explicit_floors=S3_WAVE_B_FLOORS,
    )
    w_wb = capped_wb["weights_by_name"]

    # HARD ASSERTS mandated by Stage-3 design
    assert w_wb["exp_farm3_cross"] >= 0.15 - 1e-6, f"exp_farm3_cross weight {w_wb['exp_farm3_cross']} < 0.15!"
    assert w_wb["exp_farm3_self"] >= 0.15 - 1e-6, f"exp_farm3_self weight {w_wb['exp_farm3_self']} < 0.15!"

    cells_19 = cache.build_cells_map(shas_19, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    wb_meta_json = LOG_ROOT / "wave_b_s3_train_meta.json"
    export_v5_payoff_json(
        wb_meta_json,
        names_19,
        capped_wb["weights"],
        M_19,
        meta={
            "phase": "offside_farm_stage3_wave_b_train_meta",
            "sim_hash": sim_hash,
            "mask_version": V5_MASK_VERSION,
            "games_per_pair": H2H_GAMES,
            "solver": capped_wb["solver"],
            "eligible_farming_mains": ["farm_s3_macro", "farm_s3_combat"],
            "paths": {m["name"]: m["league_path"] for m in pop_19},
            "roles": {m["name"]: m["role"] for m in pop_19},
            "cells": cells_19,
            "dual_weight": 0.50,
            "qre_tau": 0.14,
            "single_cap": 0.24,
            "min_floor": 0.01,
            "explicit_floors": S3_WAVE_B_FLOORS,
            "eff_support": round(float(capped_wb["eff_support"]), 4),
        },
    )
    _log(
        "[Wave-B S3 Train Meta] VERIFIED ASSERTS | eff_support=%.2f | weights: %s"
        % (
            float(capped_wb["eff_support"]),
            ", ".join(f"{k}={100.0 * v:.2f}%" for k, v in w_wb.items()),
        )
    )

    # 2. Init = best S3 Wave-A main; Anchor = same if Max 2-0+ >= 1.40 & EarlyFarm >= 90%, else BEST_FOUNDATION_CKPT
    best_wave_a = str(aud["best_wave_a_main"])
    if best_wave_a == "farm_s3_macro":
        init_ckpt = MACRO_SAVE_DIR / "ckpt_u1200.pt"
        best_max20 = float(aud["farm_s3_macro_max20"])
        best_ef = float(aud["farm_s3_macro_ef"])
    else:
        init_ckpt = COMBAT_SAVE_DIR / "ckpt_u1100.pt"
        best_max20 = float(aud["farm_s3_combat_max20"])
        best_ef = float(aud["farm_s3_combat_ef"])

    if best_max20 >= 1.40 and best_ef >= 90.0:
        kla_ckpt = init_ckpt
        kla_label = f"{best_wave_a} (Max20={best_max20:.2f}, EF={best_ef:.1f}%)"
    else:
        kla_ckpt = Path(str(f_info["best_foundation_ckpt"]))
        kla_label = f"foundation_u{f_info['best_foundation_u']} ({best_wave_a} Max20={best_max20:.2f}, EF={best_ef:.1f}%)"
    _log(f"[Wave-B S3 Init/KLA] init={best_wave_a} | kl_anchor={kla_label}")

    if not (WB_SAVE_DIR / "ckpt_u1000.pt").is_file():
        log_file = LOG_ROOT / "farm_s3_wB.log"
        dt = _run_cmd(
            [
                PY_EXE, "rl/train_v5.py",
                "--map-paths", OFFSIDE_MAP,
                "--map-summary-dim", "48",
                "--init-ckpt", str(init_ckpt),
                "--save-dir", str(WB_SAVE_DIR),
                "--run-name", "farm_s3_wB",
                "--league-dir", str(LEAGUE_S3_WAVE_B_DIR),
                "--league-frac", "0.82",
                "--pfsp-mode", "nash",
                "--payoff-json", str(wb_meta_json),
                "--pfsp-k-sim", "6",
                "--pfsp-switch-every", "3",
                "--no-dual-selfplay",
                "--v4-league-dir", V4_SPARRING_DIR,
                "--v4-league-frac", "0.0625",
                "--v4-allow-hash-mismatch",
                "--mode", "30",
                "--shaping", "0.0",
                "--sim2real",
                "--search-every", "0",
                "--wait1-only",
                "--disable-reserve",
                "--allow-hash-mismatch",
                "--num-envs", "512",
                "--rollout-steps", "256",
                "--updates", "1000",
                "--ppo-epochs", "2",
                "--minibatches", "8",
                "--critic-warmup-updates", "40",
                "--lr", "1.0e-4",
                "--lr-end", "3.5e-5",
                "--critic-lr", "3e-4",
                "--ent-coef", "0.0025",
                "--ent-coef-end", "0.0005",
                "--sub-ent-mult", "0.05",
                "--clip-coef", "0.15",
                "--target-kl", "0.015",
                "--gamma", "1.0",
                "--gae-lambda", "0.998",
                "--kl-anchor-ckpt", str(kla_ckpt),
                "--kl-anchor-coef", "0.028",
                "--kl-anchor-coef-end", "0.0",
                "--kl-anchor-anneal-end", "500",
                "--kl-anchor-max-round", "12",
                "--kl-anchor-nonwait-mult", "6.0",
                "--fork-archive", FORK_ARCHIVE_TRAIN,
                "--fork-prob", "0.25",
                "--fork-prob-end", "0.15",
                "--fork-anneal-start", "150",
                "--fork-anneal-end", "700",
                "--fork-schedule", "linear",
                "--fork-include-bots",
                "--fork-burnin", "12",
                "--log-every", "10",
                "--save-every", "50",
                "--seed", "3504",
                "--log-file", str(log_file),
            ],
            desc="Step 3.3 Wave-B Train farm_s3_wB (1000u, T=256, mode=30)",
        )
    else:
        dt = 0.0
        _log("[Step 3.3 Wave-B] ckpt_u1000.pt already exists.")

    exp_farm3_cross_pt = CKPT_ROOT / "exp_farm3_cross" / "latest.pt"
    probes: Dict[str, Any] = {}
    for u in (200, 500, 750, 1000):
        ck = WB_SAVE_DIR / f"ckpt_u{u}.pt"
        rep = eval_offside_suite(ck, "fast", f"farm_s3_wB_u{u:04d}_fast")
        fs = _extract_fast_summary(rep)
        h2h_x = eval_probe_h2h_100g(
            ck, exp_farm3_cross_pt,
            opp_label="exp_farm3_cross",
            out_stem=f"farm_s3_wB_u{u:04d}_vs_exp_farm3_cross_100g",
            sim_hash=sim_hash,
            seed=36400 + u,
        )
        m5d = eval_m5d_bot_forks(
            ck, bot_mode=BOT_MODE_DFA_REF, bot_label="DfaRef", n_games=100,
            out_stem=f"farm_s3_wB_u{u:04d}_m5d_dfaref_100g", seed=35700 + u,
        )
        probes[f"u{u}"] = {
            **fs,
            "vs_exp_farm3_cross_wr": float(h2h_x["wr_pct"]),
            "vs_exp_farm3_cross_wdl": h2h_x["wdl"],
            "m5d_dfaref_wr": float(m5d["wr_pct"]),
            "m5d_gz_per_g": float(m5d["telemetry"]["gz_per_g"]),
            "m5d_smfc_per_g": float(m5d["telemetry"]["smfc_per_g"]),
        }
        ps = probes[f"u{u}"]
        _log(
            f"[farm_s3_wB U{u}] Fast={ps['fast_passed']}/{ps['fast_total']} | "
            f"EF={ps['early_farm_pct']:.1f}% Max20={ps['max_20_plus']:.2f} Conv={ps['conv_ratio']:.3f} | "
            f"DfaRef={ps['dfa_ref_wr']:.1f}% R13={ps['r13_pun_wr']:.1f}% | "
            f"M4={ps['m4_mean_wr']:.1f}% (F={ps['m4_farmed_wr']:.1f}%) | "
            f"vs_expF3X={ps['vs_exp_farm3_cross_wr']:.1f}% | M5d={ps['m5d_dfaref_wr']:.1f}% (GZ={ps['m5d_gz_per_g']:.2f})"
        )

    wb_final_ckpt = WB_SAVE_DIR / "ckpt_u1000.pt"
    rep_wb = eval_offside_suite(wb_final_ckpt, "full", "farm_s3_wB_u1000_full")
    m5d_wb_dfa = eval_m5d_bot_forks(
        wb_final_ckpt, bot_mode=BOT_MODE_DFA_REF, bot_label="DfaRef", n_games=200,
        out_stem="farm_s3_wB_m5d_dfaref_200g", seed=35800,
    )
    m5d_wb_gm = eval_m5d_bot_forks(
        wb_final_ckpt, bot_mode=BOT_MODE_GRANDMASTER, bot_label="Grandmaster", n_games=200,
        out_stem="farm_s3_wB_m5d_gm_200g", seed=35900,
    )

    extra_audits: Dict[str, str] = {}
    wb_500 = float(probes["u500"]["max_20_plus"])
    wb_1000 = float(probes["u1000"]["max_20_plus"])
    if wb_500 > 1e-6 and ((wb_500 - wb_1000) / wb_500) > 0.20:
        _log(f"[Tail Drift >20%] farm_s3_wB Max 2-0+ drifted {wb_500:.2f} -> {wb_1000:.2f}; auditing u500 full!")
        eval_offside_suite(WB_SAVE_DIR / "ckpt_u500.pt", "full", "farm_s3_wB_u0500_full")
        extra_audits["farm_s3_wB_u500"] = str(LOG_ROOT / "farm_s3_wB_u0500_full.json")

    # Import M4 10 pairs from full eval & evaluate remaining 9 pairs -> 20x20 Exact LP
    m4_shas = {m["name"]: m["sha256"] for m in pop_19[:10]}
    wb_sha = sha256_file(wb_final_ckpt)
    _import_m4_from_full_eval(wb_sha, LOG_ROOT / "farm_s3_wB_u1000_full.json", m4_shas, cache, sim_hash)

    pop_20: List[Dict[str, Any]] = [dict(m) for m in pop_19]
    pop_20.append({
        "name": "farm_s3_wB",
        "role": "main",
        "path": str(wb_final_ckpt.resolve()),
        "sha256": wb_sha,
    })
    _eval_missing_h2h_pairs_gpu(pop_20, cache, sim_hash, tag_prefix="wave_b_20x20", seed_base=341000)

    lp20 = _solve_and_export_lp(pop_20, cache, sim_hash, LOG_ROOT / "payoff_20x20_lp.json", "offside_farm_s3_20x20_lp")

    # Also evaluate M6 exploiters vs 3-Stage-3-main symmetric Nash
    f3 = [m for m in pop_20 if m["name"] in ("farm_s3_macro", "farm_s3_combat", "farm_s3_wB")]
    f3_names = [m["name"] for m in f3]
    f3_shas = [m["sha256"] for m in f3]
    M_f3, _, _ = cache.build_matrix(f3_shas, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    nash_f3 = solve_symmetric_nash(M_f3, n_boot=0)
    f3_w_map = {nm: float(w) for nm, w in zip(f3_names, nash_f3.weights.tolist())}
    m6_vs_f3: Dict[str, Any] = {}
    for ename in ("exp_farm3_self", "exp_farm3_cross"):
        e_sha = next(m["sha256"] for m in pop_20 if m["name"] == ename)
        ps_d: Dict[str, float] = {}
        wdl_d: Dict[str, Tuple[int, int, int]] = {}
        ss_d: Dict[str, List[float]] = {}
        all_ss = True
        for fm in f3:
            rec = cache.get(e_sha, fm["sha256"], sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
            assert rec is not None
            ps_d[fm["name"]] = float(rec["score"])
            wdl_d[fm["name"]] = (int(rec["w"]), int(rec["d"]), int(rec["l"]))
            if rec.get("seed_scores"):
                ss_d[fm["name"]] = [float(x) for x in rec["seed_scores"]]
            else:
                all_ss = False
        m6_vs_f3[ename] = evaluate_exploiter_vs_nash_mixture(
            ps_d, f3_w_map, seed_scores_by_member=(ss_d if all_ss else None), member_wdl=wdl_d, n_boot=5000, seed=34199
        )

    info = {
        "skipped": False,
        "sim_hash": sim_hash,
        "init_from": best_wave_a,
        "kl_anchor": kla_label,
        "train_elapsed_s": round(dt, 1),
        "probes": probes,
        "farm_s3_wB_tier1": f"{rep_wb['gates']['tier1_pass']['passed_count']}/{rep_wb['gates']['tier1_pass']['total_count']}",
        "farm_s3_wB_tier2": f"{rep_wb['gates']['tier2_stretch']['passed_count']}/{rep_wb['gates']['tier2_stretch']['total_count']}",
        "farm_s3_wB_m4_wr": float(rep_wb["modules"]["m4_v5_gauntlet"]["mean_score_pct"]),
        "farm_s3_wB_max20": float(rep_wb["modules"]["m1_farming_telemetry"]["pooled_full_games"]["max_20_plus"]),
        "extra_boundary_audits": extra_audits,
        "m5d_full": {
            "dfaref_200g": {
                "wdl": m5d_wb_dfa["wdl"], "wr_pct": m5d_wb_dfa["wr_pct"],
                "paired_ci95_pct": m5d_wb_dfa["paired_ci95_pct"], "seat_skew_pp": m5d_wb_dfa["seat_skew_pp"],
                "gz_per_g": m5d_wb_dfa["telemetry"]["gz_per_g"], "smfc_per_g": m5d_wb_dfa["telemetry"]["smfc_per_g"],
                "peak_30_r18": m5d_wb_dfa["telemetry"]["peak_30_plus_r18"],
                "peak_42_r22": m5d_wb_dfa["telemetry"]["peak_42_brf_r22"],
                "net_brf": m5d_wb_dfa["telemetry"]["net_new_42_brf"],
            },
            "grandmaster_200g": {
                "wdl": m5d_wb_gm["wdl"], "wr_pct": m5d_wb_gm["wr_pct"],
                "paired_ci95_pct": m5d_wb_gm["paired_ci95_pct"], "seat_skew_pp": m5d_wb_gm["seat_skew_pp"],
                "gz_per_g": m5d_wb_gm["telemetry"]["gz_per_g"], "smfc_per_g": m5d_wb_gm["telemetry"]["smfc_per_g"],
                "peak_30_r18": m5d_wb_gm["telemetry"]["peak_30_plus_r18"],
                "peak_42_r22": m5d_wb_gm["telemetry"]["peak_42_brf_r22"],
                "net_brf": m5d_wb_gm["telemetry"]["net_new_42_brf"],
            },
        },
        "wave_b_train_meta_json": str(wb_meta_json),
        "pop_20": pop_20,
        "lp_20x20": lp20,
        "farm3_nash": f3_w_map,
        "m6_vs_farm3_nash": m6_vs_f3,
    }
    _mark_done(tag, info)
    return info


# =============================================================================
# CLI Entrypoint
# =============================================================================

def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Offside-Only Stage-3 Farming Mastery GPU Campaign Orchestrator")
    p.add_argument(
        "--stage",
        choices=("all", "3.1", "3.2a", "3.2b_macro", "3.2b_combat", "3.3_audit", "3.3_m6", "3.3_waveb"),
        default="all",
    )
    p.add_argument("--force-wave-b", action="store_true", help="Force Wave-B even if trigger condition is not met")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    sim_hash = _verify_env()
    _log(f"[PREFLIGHT] sim_hash={sim_hash} (VERIFIED) | stage={args.stage}")

    if args.stage in ("all", "3.1"):
        run_step_3_1(sim_hash)
    if args.stage in ("all", "3.2a"):
        run_step_3_2a(sim_hash)
    if args.stage in ("all", "3.2b_macro"):
        run_step_3_2b_macro(sim_hash)
    if args.stage in ("all", "3.2b_combat"):
        run_step_3_2b_combat(sim_hash)
    if args.stage in ("all", "3.3_audit"):
        run_step_3_3_audit(sim_hash)
    if args.stage in ("all", "3.3_m6"):
        run_step_3_3_m6(sim_hash)
    if args.stage in ("all", "3.3_waveb"):
        run_step_3_3_wave_b(sim_hash, force=bool(args.force_wave_b))

    _log(f"[CAMPAIGN STAGE '{args.stage}' FINISHED]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
