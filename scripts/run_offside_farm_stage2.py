"""
Offside-Only Stage-2 Farming GPU Campaign Orchestrator (`scripts/run_offside_farm_stage2.py`).

100% Offside-Only (`data/maps/offside.toml`, `map_summary_dim=48`, `--sim2real`, `--shaping 0.0`,
`--search-every 0`, `--wait1-only`, `--disable-reserve`), fully resumable via `.done_*.json`
markers under `logs/offside_farm_s2/` and cached 400g mirrored Offside H2H payoffs.

Stages:
  - 2.1       : Fork-Aware `v5_farm_seed_v2.pt` (Online `DfaRef` DAgger v2, mode=34, 250u,
                fork_prob=0.25) + immediate `--tier seed` & `--tier fast` audits.
  - 2.2a      : Wave-A Main 1 `farm_s1_macro` (1200u, T=256, mode=34, KLA 0.035->0@U700,
                500u pure-RL tail, cycle_updates=200 in isolated league_s1_macro/) + fast probes
                at U200, U400, U700, U900, U1200.
  - 2.2b      : Wave-A Main 2 `farm_s2_combat` (1000u, T=256, mode=30, init=track1_u300,
                capped+anchored Nash PFSP over 11-member league_s2_combat/, KLA 0.028->0@U550,
                450u pure-RL tail) + fast probes at U200, U400, U550, U800, U1000.
  - 2.3_audit : Official `--tier full` M1-M5 audits on `farm_s1_macro` & `farm_s2_combat`
                (+ KLA=0 boundary audit if >20% Max 2-0+ tail drift), 400g H2H between them,
                and 12x12 Offside Exact LP (`solve_restricted_minimax_deploy`).
  - 2.3_m6    : M6 Fresh 85.2M (650u @ T=256, N=512) Dual-Basin Exploiters (`exp_farm2_self`,
                `exp_farm2_cross`) targeting ONLY `{farm_s1_macro, farm_s2_combat}` symmetric Nash,
                400g mirrored evals vs all 12 + each other (14x14 matrix), exact mixture
                exploitability, and 14x14 Offside Exact LP.
  - 2.3_waveb : Conditional Wave-B Counter-Farm Main `farm_wB_counter` (900u, T=256, mode=30,
                KLA 0.025->0@U450, 450u pure-RL tail) if either M6 exploiter >55% vs Wave-A
                farming mains OR best Wave-A main <18/20 Tier-1 PASS gates; fast probes + full
                audit + 400g H2H vs Wave-A & M6 + 15x15 Offside Exact LP.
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
    sha256_file,
    solve_capped_anchored_train_meta,
    solve_restricted_minimax_deploy,
    solve_symmetric_nash,
)
from rl.train_v5 import (
    V5_MASK_VERSION,
    V5_OBS_DIM,
    build_sim2real_obs_mask,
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
FORK_ARCHIVE_TRAIN = "data/fork_archives/offside_v2026_4_r16_28_train.btdbarch"
V4_SPARRING_DIR = "checkpoints_v5_nash_psro_r8/v4_sparring_pool"

R17_WAVE_B_DIR = REPO_ROOT / "checkpoints_r17_gen8" / "wave_b_league"
R17_PAYOFF_CACHE = REPO_ROOT / "logs" / "r17_gen8" / "payoff_cache.json"
TRACK1_U300_CKPT = REPO_ROOT / "checkpoints_offside_farm" / "track1_ppo" / "ckpt_u300.pt"
TRACK1_U300_FULL_JSON = REPO_ROOT / "logs" / "offside_farm_ab" / "track1_u300_full.json"

CKPT_ROOT = REPO_ROOT / "checkpoints_offside_farm_s2"
LOG_ROOT = REPO_ROOT / "logs" / "offside_farm_s2"
PAIR_EVAL_DIR = LOG_ROOT / "pair_evals"
PAYOFF_CACHE_PATH = LOG_ROOT / "payoff_cache.json"

SEED_V2_CKPT = CKPT_ROOT / "v5_farm_seed_v2.pt"
WAVE_A_LEAGUE_DIR = CKPT_ROOT / "wave_a_league"
LEAGUE_S1_MACRO_DIR = CKPT_ROOT / "league_s1_macro"
LEAGUE_S2_COMBAT_DIR = CKPT_ROOT / "league_s2_combat"
M6_TARGET_LEAGUE_DIR = CKPT_ROOT / "m6_target_league"
LEAGUE_WAVE_B_DIR = CKPT_ROOT / "league_wave_b"

S1_SAVE_DIR = CKPT_ROOT / "farm_s1_macro"
S2_SAVE_DIR = CKPT_ROOT / "farm_s2_combat"
WB_SAVE_DIR = CKPT_ROOT / "farm_wB_counter"

H2H_GAMES = 400
H2H_SEED_START = 110001
H2H_SEED_END = 110200
H2H_BATCH_SIZE = 256
H2H_FRAME_SKIP = 6
H2H_MAX_TICKS = 20000

# Exact 10 M4 Gauntlet members (matching scripts/eval_offside_farm_suite.py & R17 Gen8 roles)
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

WAVE_A_11_MEMBERS: List[Dict[str, str]] = [
    *M4_MEMBERS,
    {"name": "track1_u300", "role": "main", "src": str(TRACK1_U300_CKPT)},
]

STAGE2A_EXPLICIT_FLOORS: Dict[str, float] = {
    "track1_u300": 0.10,
    "exp_r17a_cross": 0.12,
    "r17_s4_jugg_macro": 0.10,
    "r17_s3_tempo_jugg": 0.10,
    "r17_s1_gen": 0.10,
    "r16_s1_gen": 0.09,
    "exp_r16_self": 0.10,
    "r16_s6_counter_b": 0.09,
}

WAVE_B_EXPLICIT_FLOORS: Dict[str, float] = {
    "farm_s1_macro": 0.12,
    "farm_s2_combat": 0.12,
    "r17_s4_jugg_macro": 0.06,
    "exp_r17a_cross": 0.06,
    "r17_s3_tempo_jugg": 0.06,
    "exp_r16_self": 0.05,
    "r17_s2_jugg_def": 0.05,
}


# =============================================================================
# Core Utilities
# =============================================================================

def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _log(msg: str) -> None:
    line = f"[{_utc_now()}][OffsideFarmS2] {msg}"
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
        REPO_ROOT / V4_SPARRING_DIR,
        R17_PAYOFF_CACHE,
        TRACK1_U300_CKPT,
        TRACK1_U300_FULL_JSON,
    ):
        if not req.exists():
            raise FileNotFoundError(f"Missing required asset: {req}")
    for m in M4_MEMBERS:
        if not Path(m["src"]).is_file():
            raise FileNotFoundError(f"Missing M4 checkpoint: {m['src']}")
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
        "max_20_plus": float(m1["max_20_plus"]),
        "conv_ratio": float(m1["conv_ratio"]),
        "upg_farm_p1": float(m1["upg_farm_p1"]),
        "first_20_r": float(m1["mean_first_20_round_r8"]) if m1["mean_first_20_round_r8"] is not None else 0.0,
        "peak_30_r18": float(m1["peak_30_plus_r18"]) if m1["peak_30_plus_r18"] is not None else 0.0,
        "peak_42_r22": float(m1["peak_42_brf_r22"]) if m1["peak_42_brf_r22"] is not None else 0.0,
        "sell_def_pct": float(m1["farm_sell_to_defend_pct"]) if m1["farm_sell_to_defend_pct"] is not None else 0.0,
        "dfa_ref_wr": float(m2["dfa_ref"]["wr_pct"]),
        "r13_pun_wr": float(m2["r13_punisher"]["wr_pct"]),
        "m3_macro_wr": float(m3["matches"]["v4_macro_v1"]["score_pct"]),
        "m3_c3_wr": float(m3["matches"]["c3_t128_fork25"]["score_pct"]),
        "m4_mean_wr": float(m4["mean_score_pct"]),
        "m4_farmed_wr": float(m4["pooled_farmed_vs_zero_farm"]["farmed"]["wr_pct"]),
        "m4_farmed_rate": float(m4["pooled_farmed_vs_zero_farm"]["farmed"]["share_pct"]),
        "m5_randlock_wr": float(m5_rand["score_pct"]),
        "m5_smfc": float(m5_tel["smfc_per_g"]),
        "m5_gz": float(m5_tel["gz_per_g"]),
        "m5_peak_30": float(m5_tel["peak_30_plus_r18"]) if m5_tel["peak_30_plus_r18"] is not None else 0.0,
        "m5_peak_42": float(m5_tel["peak_42_brf_r22"]) if m5_tel["peak_42_brf_r22"] is not None else 0.0,
    }


def _populate_11_league(dst_dir: Path, *, clean: bool = True) -> List[Dict[str, Any]]:
    if clean and dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    pop: List[Dict[str, Any]] = []
    for m in WAVE_A_11_MEMBERS:
        dst = dst_dir / f"{m['name']}.pt"
        digest = _copy_if_changed(Path(m["src"]), dst)
        pop.append({
            "name": m["name"],
            "role": m["role"],
            "path": str(Path(m["src"]).resolve()),
            "league_path": dst.as_posix(),
            "sha256": digest,
        })
    return pop


def _import_r17_10x10_pairs(
    members: Sequence[Mapping[str, Any]],
    dst_cache: PayoffMatrixCache,
    sim_hash: str,
) -> int:
    src_cache = PayoffMatrixCache(R17_PAYOFF_CACHE)
    shas = [str(m["sha256"]) for m in members]
    imported = 0
    for i in range(len(members)):
        for j in range(i + 1, len(members)):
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
        w = int(m["wins"])
        d = int(m["draws"])
        l = int(m["losses"])
        n = w + d + l
        if n != H2H_GAMES:
            raise ValueError(f"Expected {H2H_GAMES}g for {opp_name}, got {n}")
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
            subject_sha,
            opp_sha,
            sim_hash,
            V5_MASK_VERSION,
            H2H_GAMES,
            H2H_SEED_START,
            H2H_SEED_END,
            rec_ab,
            auto_save=False,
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
            p,
            device,
            amp_dtype,
            strategy_z="",
            expected_sim_hash=sim_hash,
            allow_hash_mismatch=True,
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
            model_a,
            model_b,
            DATA_DIR,
            [OFFSIDE_MAP],
            H2H_GAMES,
            H2H_BATCH_SIZE,
            H2H_FRAME_SKIP,
            H2H_MAX_TICKS,
            False,  # native T=1.0 stochastic sampling
            sim2real_mask,
            device,
            amp_dtype,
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
            str(ma["sha256"]),
            str(mb["sha256"]),
            sim_hash,
            V5_MASK_VERSION,
            H2H_GAMES,
            H2H_SEED_START,
            H2H_SEED_END,
            rec_ab,
            auto_save=True,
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


# =============================================================================
# Step 2.1 — Fork-Aware `v5_farm_seed_v2.pt` (Online `DfaRef` DAgger v2)
# =============================================================================

def run_step_2_1(sim_hash: str) -> Dict[str, Any]:
    tag = "step_2_1_seed_v2"
    if _is_done(tag) and SEED_V2_CKPT.is_file() and (LOG_ROOT / "seed_v2_fast.json").is_file():
        _log("[Step 2.1] Already completed; loading summary.")
        return _read_json(_done_path(tag))

    _log("=== STEP 2.1: Fork-Aware v5_farm_seed_v2.pt (DfaRef DAgger v2, mode=34, fork_prob=0.25) ===")
    opp_ckpts = [
        str(R17_WAVE_B_DIR / "r17_s2_jugg_def.pt"),
        str(R17_WAVE_B_DIR / "exp_r17a_self.pt"),
        str(R17_WAVE_B_DIR / "r17_s4_jugg_macro.pt"),
        str(R17_WAVE_B_DIR / "r16_s6_counter_b.pt"),
    ]
    log_file = LOG_ROOT / "step2_1_dagger_v2.log"
    if not SEED_V2_CKPT.is_file():
        dt = _run_cmd(
            [
                PY_EXE, "rl/clone_v4_to_v5.py",
                "--teacher-mode", "dfa_ref",
                "--map-summary-dim", "48",
                "--map-paths", OFFSIDE_MAP,
                "--mode", "34",
                "--opp-v5-ckpts", *opp_ckpts,
                "--fork-archive", FORK_ARCHIVE_TRAIN,
                "--fork-prob", "0.25",
                "--fork-include-bots",
                "--fork-burnin", "12",
                "--allow-hash-mismatch",
                "--num-envs", "512",
                "--rollout-steps", "128",
                "--updates", "250",
                "--epochs", "3",
                "--minibatches", "8",
                "--beta-start", "1.0",
                "--beta-end", "0.15",
                "--label-smooth", "0.015",
                "--lr", "1.5e-3",
                "--lr-end", "1.5e-4",
                "--sim2real",
                "--wait1-only",
                "--disable-reserve",
                "--seed", "242",
                "--log-every", "10",
                "--save-every", "50",
                "--tag", "v5_farm_seed_v2",
                "--out", str(SEED_V2_CKPT),
                "--log-file", str(log_file),
            ],
            desc="Step 2.1 DfaRef DAgger v2 -> v5_farm_seed_v2.pt",
        )
    else:
        dt = 0.0
        _log(f"[Step 2.1] Reusing existing {SEED_V2_CKPT}")

    seed_rep = eval_offside_suite(SEED_V2_CKPT, "seed", "seed_v2_seed")
    fast_rep = eval_offside_suite(SEED_V2_CKPT, "fast", "seed_v2_fast")
    fast_sum = _extract_fast_summary(fast_rep)

    use_kla_max_r15 = bool(float(fast_sum["m5_randlock_wr"]) < 15.0)
    info = {
        "sim_hash": sim_hash,
        "ckpt": str(SEED_V2_CKPT),
        "dagger_elapsed_s": round(dt, 1),
        "seed_gate_passed": int(seed_rep["gates"]["seed_gate"]["passed_count"]),
        "seed_gate_total": int(seed_rep["gates"]["seed_gate"]["total_count"]),
        "fast_summary": fast_sum,
        "trigger_kl_anchor_max_round_15": use_kla_max_r15,
    }
    _log(
        f"[Step 2.1 CHECK] EarlyFarm={fast_sum['early_farm_pct']:.1f}% (>=95%?) | "
        f"Max20={fast_sum['max_20_plus']:.2f}/g (>=2.0?) | "
        f"DfaRef={fast_sum['dfa_ref_wr']:.1f}% | R13Pun={fast_sum['r13_pun_wr']:.1f}% | "
        f"M5_RandLock={fast_sum['m5_randlock_wr']:.1f}% (SMFC={fast_sum['m5_smfc']:.2f}, "
        f"GZ={fast_sum['m5_gz']:.2f}, Peak30={fast_sum['m5_peak_30']:.2f}, Peak42={fast_sum['m5_peak_42']:.2f}) | "
        f"kl_anchor_max_round_15={use_kla_max_r15}"
    )
    _mark_done(tag, info)
    return info


# =============================================================================
# Step 2.2A — Wave-A Main 1: `farm_s1_macro` (1200u, T=256, mode=34)
# =============================================================================

def run_step_2_2a(sim_hash: str) -> Dict[str, Any]:
    tag = "step_2_2a_farm_s1_macro"
    if _is_done(tag) and (S1_SAVE_DIR / "ckpt_u1200.pt").is_file():
        _log("[Step 2.2A] Already completed; loading summary.")
        return _read_json(_done_path(tag))

    _log("=== STEP 2.2A: Wave-A Main 1 farm_s1_macro (1200u, T=256, mode=34, KLA 0.035->0@U700) ===")
    _populate_11_league(WAVE_A_LEAGUE_DIR, clean=False)
    if not (S1_SAVE_DIR / "ckpt_u1200.pt").is_file():
        _populate_11_league(LEAGUE_S1_MACRO_DIR, clean=True)
        log_file = LOG_ROOT / "farm_s1_macro.log"
        dt = _run_cmd(
            [
                PY_EXE, "rl/train_v5.py",
                "--map-paths", OFFSIDE_MAP,
                "--map-summary-dim", "48",
                "--init-ckpt", str(SEED_V2_CKPT),
                "--save-dir", str(S1_SAVE_DIR),
                "--run-name", "farm_s1_macro",
                "--league-dir", str(LEAGUE_S1_MACRO_DIR),
                "--league-frac", "0.80",
                "--pfsp-mode", "hard",
                "--pfsp-k-sim", "6",
                "--pfsp-switch-every", "3",
                "--cycle-updates", "200",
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
                "--lr", "1.2e-4",
                "--lr-end", "4e-5",
                "--critic-lr", "3e-4",
                "--ent-coef", "0.0025",
                "--ent-coef-end", "0.0005",
                "--sub-ent-mult", "0.05",
                "--clip-coef", "0.15",
                "--target-kl", "0.015",
                "--gamma", "1.0",
                "--gae-lambda", "0.998",
                "--kl-anchor-ckpt", str(SEED_V2_CKPT),
                "--kl-anchor-coef", "0.035",
                "--kl-anchor-coef-end", "0.0",
                "--kl-anchor-anneal-end", "700",
                "--fork-archive", FORK_ARCHIVE_TRAIN,
                "--fork-prob", "0.30",
                "--fork-prob-end", "0.15",
                "--fork-anneal-start", "200",
                "--fork-anneal-end", "900",
                "--fork-schedule", "linear",
                "--fork-include-bots",
                "--fork-burnin", "12",
                "--log-every", "10",
                "--save-every", "100",
                "--seed", "2101",
                "--log-file", str(log_file),
            ],
            desc="Step 2.2A Train farm_s1_macro (1200u, T=256, mode=34)",
        )
    else:
        dt = 0.0
        _log("[Step 2.2A] ckpt_u1200.pt already exists; running any missing fast probes.")

    probes: Dict[str, Any] = {}
    for u in (200, 400, 700, 900, 1200):
        ck = S1_SAVE_DIR / f"ckpt_u{u}.pt"
        rep = eval_offside_suite(ck, "fast", f"farm_s1_macro_u{u:04d}_fast")
        probes[f"u{u}"] = _extract_fast_summary(rep)
        ps = probes[f"u{u}"]
        _log(
            f"[farm_s1_macro U{u}] Fast={ps['fast_passed']}/{ps['fast_total']} | "
            f"EF={ps['early_farm_pct']:.1f}% Max20={ps['max_20_plus']:.2f} Conv={ps['conv_ratio']:.3f} | "
            f"DfaRef={ps['dfa_ref_wr']:.1f}% R13={ps['r13_pun_wr']:.1f}% | "
            f"M4={ps['m4_mean_wr']:.1f}% (Farmed={ps['m4_farmed_wr']:.1f}%) | "
            f"M5={ps['m5_randlock_wr']:.1f}% (GZ={ps['m5_gz']:.2f})"
        )

    info = {
        "sim_hash": sim_hash,
        "train_elapsed_s": round(dt, 1),
        "final_ckpt": str(S1_SAVE_DIR / "ckpt_u1200.pt"),
        "probes": probes,
    }
    _mark_done(tag, info)
    return info


# =============================================================================
# Step 2.2B — Wave-A Main 2: `farm_s2_combat` (1000u, T=256, mode=30)
# =============================================================================

def _build_stage2a_train_meta(sim_hash: str) -> Tuple[Path, List[Dict[str, Any]]]:
    pop_11 = _populate_11_league(LEAGUE_S2_COMBAT_DIR, clean=True)
    cache = PayoffMatrixCache(PAYOFF_CACHE_PATH)
    n_imp_r17 = _import_r17_10x10_pairs(pop_11[:10], cache, sim_hash)
    m4_shas = {m["name"]: m["sha256"] for m in pop_11[:10]}
    t1_sha = pop_11[10]["sha256"]
    n_imp_t1 = _import_m4_from_full_eval(t1_sha, TRACK1_U300_FULL_JSON, m4_shas, cache, sim_hash)
    _log(f"[Stage2A Meta] Imported {n_imp_r17} R17 10x10 pairs + {n_imp_t1} track1_u300 M4 pairs.")

    names_11 = [m["name"] for m in pop_11]
    shas_11 = [m["sha256"] for m in pop_11]
    missing = cache.missing_pairs(shas_11, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    if missing:
        raise RuntimeError(f"Stage2A 11x11 matrix still has {len(missing)} missing pairs: {missing}")
    M_11, _, _ = cache.build_matrix(shas_11, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)

    elig_mask = [m["role"] == "main" for m in pop_11]
    capped = solve_capped_anchored_train_meta(
        M_11,
        names_11,
        elig_mask,
        dual_weight=0.50,
        qre_tau=0.14,
        single_cap=0.22,
        min_floor=0.04,
        explicit_floors=STAGE2A_EXPLICIT_FLOORS,
    )
    cells_11 = cache.build_cells_map(shas_11, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    out_meta = LOG_ROOT / "stage2a_train_meta.json"
    export_v5_payoff_json(
        out_meta,
        names_11,
        capped["weights"],
        M_11,
        meta={
            "phase": "offside_farm_stage2a_train_meta",
            "sim_hash": sim_hash,
            "mask_version": V5_MASK_VERSION,
            "games_per_pair": H2H_GAMES,
            "solver": capped["solver"],
            "paths": {m["name"]: m["league_path"] for m in pop_11},
            "roles": {m["name"]: m["role"] for m in pop_11},
            "cells": cells_11,
            "dual_weight": 0.50,
            "qre_tau": 0.14,
            "single_cap": 0.22,
            "min_floor": 0.04,
            "explicit_floors": STAGE2A_EXPLICIT_FLOORS,
            "eff_support": round(float(capped["eff_support"]), 4),
        },
    )
    _log(
        "[Stage2A Train Meta] eff_support=%.2f | weights: %s"
        % (
            float(capped["eff_support"]),
            ", ".join(f"{k}={100.0 * v:.2f}%" for k, v in capped["weights_by_name"].items()),
        )
    )
    return out_meta, pop_11


def run_step_2_2b(sim_hash: str) -> Dict[str, Any]:
    tag = "step_2_2b_farm_s2_combat"
    if _is_done(tag) and (S2_SAVE_DIR / "ckpt_u1000.pt").is_file():
        _log("[Step 2.2B] Already completed; loading summary.")
        return _read_json(_done_path(tag))

    _log("=== STEP 2.2B: Wave-A Main 2 farm_s2_combat (1000u, T=256, mode=30, Nash PFSP, KLA 0.028->0@U550) ===")
    s21 = _read_json(_done_path("step_2_1_seed_v2"))
    use_kla_max_r15 = bool(s21.get("trigger_kl_anchor_max_round_15", False))

    meta_json, _ = _build_stage2a_train_meta(sim_hash)
    if not (S2_SAVE_DIR / "ckpt_u1000.pt").is_file():
        log_file = LOG_ROOT / "farm_s2_combat.log"
        cmd = [
            PY_EXE, "rl/train_v5.py",
            "--map-paths", OFFSIDE_MAP,
            "--map-summary-dim", "48",
            "--init-ckpt", str(TRACK1_U300_CKPT),
            "--save-dir", str(S2_SAVE_DIR),
            "--run-name", "farm_s2_combat",
            "--league-dir", str(LEAGUE_S2_COMBAT_DIR),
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
            "--updates", "1000",
            "--ppo-epochs", "2",
            "--minibatches", "8",
            "--critic-warmup-updates", "40",
            "--lr", "1.2e-4",
            "--lr-end", "4e-5",
            "--critic-lr", "3e-4",
            "--ent-coef", "0.0025",
            "--ent-coef-end", "0.0005",
            "--sub-ent-mult", "0.05",
            "--clip-coef", "0.15",
            "--target-kl", "0.015",
            "--gamma", "1.0",
            "--gae-lambda", "0.998",
            "--kl-anchor-ckpt", str(SEED_V2_CKPT),
            "--kl-anchor-coef", "0.028",
            "--kl-anchor-coef-end", "0.0",
            "--kl-anchor-anneal-end", "550",
            "--fork-archive", FORK_ARCHIVE_TRAIN,
            "--fork-prob", "0.25",
            "--fork-prob-end", "0.15",
            "--fork-anneal-start", "200",
            "--fork-anneal-end", "750",
            "--fork-schedule", "linear",
            "--fork-include-bots",
            "--fork-burnin", "12",
            "--log-every", "10",
            "--save-every", "50",
            "--seed", "2202",
            "--log-file", str(log_file),
        ]
        if use_kla_max_r15:
            cmd.extend(["--kl-anchor-max-round", "15"])
            _log("[Step 2.2B SAFEGUARD] seed_v2 M5 < 15% -> enabling --kl-anchor-max-round 15")
        dt = _run_cmd(cmd, desc="Step 2.2B Train farm_s2_combat (1000u, T=256, mode=30)")
    else:
        dt = 0.0
        _log("[Step 2.2B] ckpt_u1000.pt already exists; running any missing fast probes.")

    probes: Dict[str, Any] = {}
    for u in (200, 400, 550, 800, 1000):
        ck = S2_SAVE_DIR / f"ckpt_u{u}.pt"
        rep = eval_offside_suite(ck, "fast", f"farm_s2_combat_u{u:04d}_fast")
        probes[f"u{u}"] = _extract_fast_summary(rep)
        ps = probes[f"u{u}"]
        _log(
            f"[farm_s2_combat U{u}] Fast={ps['fast_passed']}/{ps['fast_total']} | "
            f"EF={ps['early_farm_pct']:.1f}% Max20={ps['max_20_plus']:.2f} Conv={ps['conv_ratio']:.3f} | "
            f"DfaRef={ps['dfa_ref_wr']:.1f}% R13={ps['r13_pun_wr']:.1f}% | "
            f"M4={ps['m4_mean_wr']:.1f}% (Farmed={ps['m4_farmed_wr']:.1f}%) | "
            f"M5={ps['m5_randlock_wr']:.1f}% (GZ={ps['m5_gz']:.2f})"
        )

    info = {
        "sim_hash": sim_hash,
        "train_elapsed_s": round(dt, 1),
        "kl_anchor_max_round_15": use_kla_max_r15,
        "final_ckpt": str(S2_SAVE_DIR / "ckpt_u1000.pt"),
        "train_meta_json": str(meta_json),
        "probes": probes,
    }
    _mark_done(tag, info)
    return info


# =============================================================================
# Step 2.3 Part 1 & 2 — Full M1-M5 Audits & 12x12 Offside Exact LP
# =============================================================================

def run_step_2_3_audit(sim_hash: str) -> Dict[str, Any]:
    tag = "step_2_3_audit_12x12"
    if _is_done(tag):
        _log("[Step 2.3 Audit] Already completed; loading summary.")
        return _read_json(_done_path(tag))

    _log("=== STEP 2.3 PART 1 & 2: Full M1-M5 Audits + 12x12 Offside Exact LP ===")
    s2a = _read_json(_done_path("step_2_2a_farm_s1_macro"))
    s2b = _read_json(_done_path("step_2_2b_farm_s2_combat"))

    s1_final_ckpt = S1_SAVE_DIR / "ckpt_u1200.pt"
    s2_final_ckpt = S2_SAVE_DIR / "ckpt_u1000.pt"

    rep_s1 = eval_offside_suite(s1_final_ckpt, "full", "farm_s1_macro_u1200_full")
    rep_s2 = eval_offside_suite(s2_final_ckpt, "full", "farm_s2_combat_u1000_full")

    # Conditional KLA=0 boundary full audit ONLY if pure-RL tail drifted >20% on Max 2-0+
    extra_audits: Dict[str, str] = {}
    s1_m20_700 = float(s2a["probes"]["u700"]["max_20_plus"])
    s1_m20_1200 = float(s2a["probes"]["u1200"]["max_20_plus"])
    if s1_m20_700 > 1e-6 and ((s1_m20_700 - s1_m20_1200) / s1_m20_700) > 0.20:
        _log(f"[Tail Drift >20%] farm_s1_macro Max 2-0+ drifted {s1_m20_700:.2f} -> {s1_m20_1200:.2f}; auditing u700 full!")
        eval_offside_suite(S1_SAVE_DIR / "ckpt_u700.pt", "full", "farm_s1_macro_u0700_full")
        extra_audits["farm_s1_macro_u700"] = str(LOG_ROOT / "farm_s1_macro_u0700_full.json")

    s2_m20_550 = float(s2b["probes"]["u550"]["max_20_plus"])
    s2_m20_1000 = float(s2b["probes"]["u1000"]["max_20_plus"])
    if s2_m20_550 > 1e-6 and ((s2_m20_550 - s2_m20_1000) / s2_m20_550) > 0.20:
        _log(f"[Tail Drift >20%] farm_s2_combat Max 2-0+ drifted {s2_m20_550:.2f} -> {s2_m20_1000:.2f}; auditing u550 full!")
        eval_offside_suite(S2_SAVE_DIR / "ckpt_u550.pt", "full", "farm_s2_combat_u0550_full")
        extra_audits["farm_s2_combat_u550"] = str(LOG_ROOT / "farm_s2_combat_u0550_full.json")

    # Assemble 12-member population (10 M4 Gauntlet + farm_s1_macro + farm_s2_combat)
    cache = PayoffMatrixCache(PAYOFF_CACHE_PATH)
    pop_12: List[Dict[str, Any]] = []
    for m in M4_MEMBERS:
        p = Path(m["src"])
        pop_12.append({
            "name": m["name"],
            "role": m["role"],
            "path": str(p.resolve()),
            "sha256": sha256_file(p),
        })
    _import_r17_10x10_pairs(pop_12, cache, sim_hash)
    m4_shas = {m["name"]: m["sha256"] for m in pop_12}

    s1_sha = sha256_file(s1_final_ckpt)
    s2_sha = sha256_file(s2_final_ckpt)
    _import_m4_from_full_eval(s1_sha, LOG_ROOT / "farm_s1_macro_u1200_full.json", m4_shas, cache, sim_hash)
    _import_m4_from_full_eval(s2_sha, LOG_ROOT / "farm_s2_combat_u1000_full.json", m4_shas, cache, sim_hash)

    pop_12.append({"name": "farm_s1_macro", "role": "main", "path": str(s1_final_ckpt.resolve()), "sha256": s1_sha})
    pop_12.append({"name": "farm_s2_combat", "role": "main", "path": str(s2_final_ckpt.resolve()), "sha256": s2_sha})

    # Evaluate the 1 missing pair: farm_s1_macro vs farm_s2_combat (400g paired-seed mirrored)
    _eval_missing_h2h_pairs_gpu(pop_12, cache, sim_hash, tag_prefix="wave_a_12x12", seed_base=230000)

    lp12 = _solve_and_export_lp(pop_12, cache, sim_hash, LOG_ROOT / "payoff_12x12_lp.json", "offside_farm_s2_12x12_lp")

    def _main_rank(rep: Mapping[str, Any]) -> Tuple[int, float, float]:
        t1 = int(rep["gates"]["tier1_pass"]["passed_count"])
        m4_wr = float(rep["modules"]["m4_v5_gauntlet"]["mean_score_pct"])
        m4_fwr = float(rep["modules"]["m4_v5_gauntlet"]["pooled_farmed_vs_zero_farm"]["farmed"]["wr_pct"])
        return (t1, m4_wr, m4_fwr)

    best_name = "farm_s1_macro" if _main_rank(rep_s1) >= _main_rank(rep_s2) else "farm_s2_combat"
    info = {
        "sim_hash": sim_hash,
        "pop_12": pop_12,
        "farm_s1_macro_tier1": f"{rep_s1['gates']['tier1_pass']['passed_count']}/{rep_s1['gates']['tier1_pass']['total_count']}",
        "farm_s1_macro_tier2": f"{rep_s1['gates']['tier2_stretch']['passed_count']}/{rep_s1['gates']['tier2_stretch']['total_count']}",
        "farm_s1_macro_m4_wr": float(rep_s1["modules"]["m4_v5_gauntlet"]["mean_score_pct"]),
        "farm_s1_macro_max20": float(rep_s1["modules"]["m1_farming_telemetry"]["pooled_full_games"]["max_20_plus"]),
        "farm_s2_combat_tier1": f"{rep_s2['gates']['tier1_pass']['passed_count']}/{rep_s2['gates']['tier1_pass']['total_count']}",
        "farm_s2_combat_tier2": f"{rep_s2['gates']['tier2_stretch']['passed_count']}/{rep_s2['gates']['tier2_stretch']['total_count']}",
        "farm_s2_combat_m4_wr": float(rep_s2["modules"]["m4_v5_gauntlet"]["mean_score_pct"]),
        "farm_s2_combat_max20": float(rep_s2["modules"]["m1_farming_telemetry"]["pooled_full_games"]["max_20_plus"]),
        "best_wave_a_main": best_name,
        "extra_boundary_audits": extra_audits,
        "lp_12x12": lp12,
    }
    _mark_done(tag, info)
    return info


# =============================================================================
# Step 2.3 Part 3 — M6 Fresh 85.2M Dual-Basin Exploiters + 14x14 Exact LP
# =============================================================================

def run_step_2_3_m6(sim_hash: str) -> Dict[str, Any]:
    tag = "step_2_3_m6_14x14"
    if _is_done(tag):
        _log("[Step 2.3 M6] Already completed; loading summary.")
        return _read_json(_done_path(tag))

    _log("=== STEP 2.3 PART 3: M6 Fresh 85.2M (650u) Dual-Basin Exploiters + 14x14 Exact LP ===")
    aud = _read_json(_done_path("step_2_3_audit_12x12"))
    pop_12: List[Dict[str, Any]] = list(aud["pop_12"])
    best_wave_a = str(aud["best_wave_a_main"])

    cache = PayoffMatrixCache(PAYOFF_CACHE_PATH)

    # 1. Build 2-member M6 target league & symmetric Nash JSON over ONLY {farm_s1_macro, farm_s2_combat}
    if M6_TARGET_LEAGUE_DIR.exists():
        shutil.rmtree(M6_TARGET_LEAGUE_DIR)
    M6_TARGET_LEAGUE_DIR.mkdir(parents=True, exist_ok=True)
    m6_targets = [m for m in pop_12 if m["name"] in ("farm_s1_macro", "farm_s2_combat")]
    for m in m6_targets:
        dst = M6_TARGET_LEAGUE_DIR / f"{m['name']}.pt"
        _copy_if_changed(Path(m["path"]), dst)
        m["league_path"] = dst.as_posix()

    t_names = [m["name"] for m in m6_targets]
    t_shas = [m["sha256"] for m in m6_targets]
    miss2 = cache.missing_pairs(t_shas, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    if miss2:
        raise RuntimeError(f"Missing 2x2 target pair: {miss2}")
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
            "phase": "offside_farm_s2_m6_target_nash",
            "sim_hash": sim_hash,
            "mask_version": V5_MASK_VERSION,
            "games_per_pair": H2H_GAMES,
            "solver": nash_2.solver,
            "paths": {m["name"]: m["league_path"] for m in m6_targets},
            "roles": {m["name"]: "main" for m in m6_targets},
            "cells": cells_2,
        },
    )
    _log(
        f"[M6 Target Nash] {t_names[0]}={100.0*nash_2.weights[0]:.2f}%, "
        f"{t_names[1]}={100.0*nash_2.weights[1]:.2f}% (H2H {t_names[0]} vs {t_names[1]} = {100.0*M_2[0,1]:.2f}%)"
    )

    # 2. Train 2 unrestricted 650u @ T=256 (85.2M steps) Dual-Basin Exploiters
    best_wave_a_path = str((S1_SAVE_DIR / "ckpt_u1200.pt") if best_wave_a == "farm_s1_macro" else (S2_SAVE_DIR / "ckpt_u1000.pt"))
    exp_specs = [
        {"name": "exp_farm2_self",  "init_ckpt": best_wave_a_path, "init_from": best_wave_a, "seed": 2301},
        {"name": "exp_farm2_cross", "init_ckpt": str(R17_WAVE_B_DIR / "exp_r17a_cross.pt"), "init_from": "exp_r17a_cross", "seed": 2302},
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

    # 3. Assemble 14-member population & evaluate all missing 400g pairs (25 new pairs)
    pop_14: List[Dict[str, Any]] = [dict(m) for m in pop_12]
    for es in exp_specs:
        ename = es["name"]
        e_pt = CKPT_ROOT / ename / "latest.pt"
        pop_14.append({
            "name": ename,
            "role": "exploiter",
            "path": str(e_pt.resolve()),
            "sha256": sha256_file(e_pt),
        })

    _eval_missing_h2h_pairs_gpu(pop_14, cache, sim_hash, tag_prefix="m6_14x14", seed_base=231000)

    # 4. Exact M6 mixture exploitability vs {farm_s1_macro, farm_s2_combat}
    nash_w_map = {t_names[0]: float(nash_2.weights[0]), t_names[1]: float(nash_2.weights[1])}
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
            seed=23199,
        )
        m6_mix_results[ename] = ev_mix
        _log(
            f"[M6 Mixture vs Wave-A] {ename}: mix_wr={ev_mix['mixture_wr_pct']:.2f}% "
            f"CI95=[{ev_mix['ci_lo_pct']:.1f},{ev_mix['ci_hi_pct']:.1f}]% | "
            f"per_member={ {k: v['wr_pct'] for k, v in ev_mix['per_member'].items()} }"
        )

    # 5. Solve 14x14 Offside Exact LP
    lp14 = _solve_and_export_lp(pop_14, cache, sim_hash, LOG_ROOT / "payoff_14x14_lp.json", "offside_farm_s2_14x14_lp")

    max_m6_mix = max(float(v["mixture_wr_pct"]) for v in m6_mix_results.values())
    max_m6_any = max(
        float(pm["wr_pct"])
        for v in m6_mix_results.values()
        for pm in v["per_member"].values()
    )
    best_t1 = max(
        int(str(aud["farm_s1_macro_tier1"]).split("/")[0]),
        int(str(aud["farm_s2_combat_tier1"]).split("/")[0]),
    )
    trigger_wave_b = bool((max_m6_mix > 55.0) or (max_m6_any > 55.0) or (best_t1 < 18))

    info = {
        "sim_hash": sim_hash,
        "pop_14": pop_14,
        "m6_target_nash": nash_w_map,
        "exp_train_info": exp_train_info,
        "m6_mixture_results": m6_mix_results,
        "lp_14x14": lp14,
        "max_m6_mix_wr_pct": max_m6_mix,
        "max_m6_any_member_wr_pct": max_m6_any,
        "best_wave_a_tier1_passed": best_t1,
        "trigger_wave_b": trigger_wave_b,
    }
    _log(
        f"[Step 2.3 M6 VERDICT] max_m6_mix={max_m6_mix:.2f}%, max_m6_any={max_m6_any:.2f}%, "
        f"best_wave_a_T1={best_t1}/20 -> trigger_wave_b={trigger_wave_b}"
    )
    _mark_done(tag, info)
    return info


# =============================================================================
# Step 2.3 Part 4 — Conditional Wave-B Counter-Farm Main `farm_wB_counter`
# =============================================================================

def run_step_2_3_wave_b(sim_hash: str, *, force: bool = False) -> Dict[str, Any]:
    tag = "step_2_3_wave_b_15x15"
    if _is_done(tag):
        _log("[Step 2.3 Wave-B] Already completed; loading summary.")
        return _read_json(_done_path(tag))

    m6_info = _read_json(_done_path("step_2_3_m6_14x14"))
    aud = _read_json(_done_path("step_2_3_audit_12x12"))
    if not force and not bool(m6_info.get("trigger_wave_b", False)):
        _log("[Step 2.3 Wave-B] Trigger condition NOT met (M6 <= 55% AND Wave-A >= 18/20 Tier-1); skipping Wave-B.")
        info = {"skipped": True, "reason": "trigger_not_met"}
        _mark_done(tag, info)
        return info

    _log("=== STEP 2.3 PART 4: Wave-B Counter-Farm Main farm_wB_counter (900u, T=256, mode=30) ===")
    pop_14: List[Dict[str, Any]] = [dict(m) for m in m6_info["pop_14"]]
    cache = PayoffMatrixCache(PAYOFF_CACHE_PATH)

    # 1. Populate 14-member league_wave_b/
    if LEAGUE_WAVE_B_DIR.exists():
        shutil.rmtree(LEAGUE_WAVE_B_DIR)
    LEAGUE_WAVE_B_DIR.mkdir(parents=True, exist_ok=True)
    for m in pop_14:
        dst = LEAGUE_WAVE_B_DIR / f"{m['name']}.pt"
        _copy_if_changed(Path(m["path"]), dst)
        m["league_path"] = dst.as_posix()

    names_14 = [m["name"] for m in pop_14]
    shas_14 = [m["sha256"] for m in pop_14]
    miss14 = cache.missing_pairs(shas_14, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    if miss14:
        raise RuntimeError(f"Wave-B 14x14 matrix missing {len(miss14)} pairs!")
    M_14, _, _ = cache.build_matrix(shas_14, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)

    elig_14 = [m["role"] == "main" for m in pop_14]
    capped_wb = solve_capped_anchored_train_meta(
        M_14,
        names_14,
        elig_14,
        dual_weight=0.50,
        qre_tau=0.14,
        single_cap=0.28,
        min_floor=0.02,
        explicit_floors=WAVE_B_EXPLICIT_FLOORS,
    )
    cells_14 = cache.build_cells_map(shas_14, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    wb_meta_json = LOG_ROOT / "wave_b_train_meta.json"
    export_v5_payoff_json(
        wb_meta_json,
        names_14,
        capped_wb["weights"],
        M_14,
        meta={
            "phase": "offside_farm_stage2_wave_b_train_meta",
            "sim_hash": sim_hash,
            "mask_version": V5_MASK_VERSION,
            "games_per_pair": H2H_GAMES,
            "solver": capped_wb["solver"],
            "paths": {m["name"]: m["league_path"] for m in pop_14},
            "roles": {m["name"]: m["role"] for m in pop_14},
            "cells": cells_14,
            "dual_weight": 0.50,
            "qre_tau": 0.14,
            "single_cap": 0.28,
            "min_floor": 0.02,
            "explicit_floors": WAVE_B_EXPLICIT_FLOORS,
            "eff_support": round(float(capped_wb["eff_support"]), 4),
        },
    )
    _log(
        "[Wave-B Train Meta] eff_support=%.2f | weights: %s"
        % (
            float(capped_wb["eff_support"]),
            ", ".join(f"{k}={100.0 * v:.2f}%" for k, v in capped_wb["weights_by_name"].items()),
        )
    )

    # 2. Pick init = best Wave-A Farming Main; KLA anchor = same main if Max 2-0+ >= 1.60/g, else v5_farm_seed_v2.pt
    best_wave_a = str(aud["best_wave_a_main"])
    if best_wave_a == "farm_s1_macro":
        init_ckpt = S1_SAVE_DIR / "ckpt_u1200.pt"
        best_max20 = float(aud["farm_s1_macro_max20"])
    else:
        init_ckpt = S2_SAVE_DIR / "ckpt_u1000.pt"
        best_max20 = float(aud["farm_s2_combat_max20"])

    if best_max20 >= 1.60:
        kla_ckpt = init_ckpt
        kla_label = best_wave_a
    else:
        kla_ckpt = SEED_V2_CKPT
        kla_label = "v5_farm_seed_v2"
    _log(f"[Wave-B Init/KLA] init={best_wave_a} (Max20={best_max20:.2f}/g) | kl_anchor={kla_label}")

    if not (WB_SAVE_DIR / "ckpt_u900.pt").is_file():
        log_file = LOG_ROOT / "farm_wB_counter.log"
        dt = _run_cmd(
            [
                PY_EXE, "rl/train_v5.py",
                "--map-paths", OFFSIDE_MAP,
                "--map-summary-dim", "48",
                "--init-ckpt", str(init_ckpt),
                "--save-dir", str(WB_SAVE_DIR),
                "--run-name", "farm_wB_counter",
                "--league-dir", str(LEAGUE_WAVE_B_DIR),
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
                "--updates", "900",
                "--ppo-epochs", "2",
                "--minibatches", "8",
                "--critic-warmup-updates", "40",
                "--lr", "1.2e-4",
                "--lr-end", "4e-5",
                "--critic-lr", "3e-4",
                "--ent-coef", "0.0025",
                "--ent-coef-end", "0.0005",
                "--sub-ent-mult", "0.05",
                "--clip-coef", "0.15",
                "--target-kl", "0.015",
                "--gamma", "1.0",
                "--gae-lambda", "0.998",
                "--kl-anchor-ckpt", str(kla_ckpt),
                "--kl-anchor-coef", "0.025",
                "--kl-anchor-coef-end", "0.0",
                "--kl-anchor-anneal-end", "450",
                "--fork-archive", FORK_ARCHIVE_TRAIN,
                "--fork-prob", "0.25",
                "--fork-prob-end", "0.15",
                "--fork-anneal-start", "150",
                "--fork-anneal-end", "650",
                "--fork-schedule", "linear",
                "--fork-include-bots",
                "--fork-burnin", "12",
                "--log-every", "10",
                "--save-every", "50",
                "--seed", "2404",
                "--log-file", str(log_file),
            ],
            desc="Step 2.3 Wave-B Train farm_wB_counter (900u, T=256, mode=30)",
        )
    else:
        dt = 0.0
        _log("[Step 2.3 Wave-B] ckpt_u900.pt already exists.")

    probes: Dict[str, Any] = {}
    for u in (200, 450, 700, 900):
        ck = WB_SAVE_DIR / f"ckpt_u{u}.pt"
        rep = eval_offside_suite(ck, "fast", f"farm_wB_counter_u{u:04d}_fast")
        probes[f"u{u}"] = _extract_fast_summary(rep)
        ps = probes[f"u{u}"]
        _log(
            f"[farm_wB_counter U{u}] Fast={ps['fast_passed']}/{ps['fast_total']} | "
            f"EF={ps['early_farm_pct']:.1f}% Max20={ps['max_20_plus']:.2f} Conv={ps['conv_ratio']:.3f} | "
            f"DfaRef={ps['dfa_ref_wr']:.1f}% R13={ps['r13_pun_wr']:.1f}% | "
            f"M4={ps['m4_mean_wr']:.1f}% (Farmed={ps['m4_farmed_wr']:.1f}%) | "
            f"M5={ps['m5_randlock_wr']:.1f}% (GZ={ps['m5_gz']:.2f})"
        )

    wb_final_ckpt = WB_SAVE_DIR / "ckpt_u900.pt"
    rep_wb = eval_offside_suite(wb_final_ckpt, "full", "farm_wB_counter_u0900_full")

    extra_audits: Dict[str, str] = {}
    wb_m20_450 = float(probes["u450"]["max_20_plus"])
    wb_m20_900 = float(probes["u900"]["max_20_plus"])
    if wb_m20_450 > 1e-6 and ((wb_m20_450 - wb_m20_900) / wb_m20_450) > 0.20:
        _log(f"[Tail Drift >20%] farm_wB_counter Max 2-0+ drifted {wb_m20_450:.2f} -> {wb_m20_900:.2f}; auditing u450 full!")
        eval_offside_suite(WB_SAVE_DIR / "ckpt_u450.pt", "full", "farm_wB_counter_u0450_full")
        extra_audits["farm_wB_counter_u450"] = str(LOG_ROOT / "farm_wB_counter_u0450_full.json")

    # Import M4 10 pairs from full eval & run 4 remaining H2H pairs (vs farm_s1_macro, farm_s2_combat, exp_farm2_self, exp_farm2_cross)
    m4_shas = {m["name"]: m["sha256"] for m in pop_14[:10]}
    wb_sha = sha256_file(wb_final_ckpt)
    _import_m4_from_full_eval(wb_sha, LOG_ROOT / "farm_wB_counter_u0900_full.json", m4_shas, cache, sim_hash)

    pop_15: List[Dict[str, Any]] = [dict(m) for m in pop_14]
    pop_15.append({
        "name": "farm_wB_counter",
        "role": "main",
        "path": str(wb_final_ckpt.resolve()),
        "sha256": wb_sha,
    })
    _eval_missing_h2h_pairs_gpu(pop_15, cache, sim_hash, tag_prefix="wave_b_15x15", seed_base=241000)

    lp15 = _solve_and_export_lp(pop_15, cache, sim_hash, LOG_ROOT / "payoff_15x15_lp.json", "offside_farm_s2_15x15_lp")

    # Also compute M6 exploiters vs 3-farming-main symmetric Nash
    f3 = [m for m in pop_15 if m["name"] in ("farm_s1_macro", "farm_s2_combat", "farm_wB_counter")]
    f3_names = [m["name"] for m in f3]
    f3_shas = [m["sha256"] for m in f3]
    M_f3, _, _ = cache.build_matrix(f3_shas, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    nash_f3 = solve_symmetric_nash(M_f3, n_boot=0)
    f3_w_map = {nm: float(w) for nm, w in zip(f3_names, nash_f3.weights.tolist())}
    m6_vs_f3: Dict[str, Any] = {}
    for ename in ("exp_farm2_self", "exp_farm2_cross"):
        e_sha = next(m["sha256"] for m in pop_15 if m["name"] == ename)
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
            ps_d, f3_w_map, seed_scores_by_member=(ss_d if all_ss else None), member_wdl=wdl_d, n_boot=5000, seed=24199
        )

    info = {
        "skipped": False,
        "sim_hash": sim_hash,
        "init_from": best_wave_a,
        "kl_anchor": kla_label,
        "train_elapsed_s": round(dt, 1),
        "probes": probes,
        "farm_wB_counter_tier1": f"{rep_wb['gates']['tier1_pass']['passed_count']}/{rep_wb['gates']['tier1_pass']['total_count']}",
        "farm_wB_counter_tier2": f"{rep_wb['gates']['tier2_stretch']['passed_count']}/{rep_wb['gates']['tier2_stretch']['total_count']}",
        "farm_wB_counter_m4_wr": float(rep_wb["modules"]["m4_v5_gauntlet"]["mean_score_pct"]),
        "farm_wB_counter_max20": float(rep_wb["modules"]["m1_farming_telemetry"]["pooled_full_games"]["max_20_plus"]),
        "extra_boundary_audits": extra_audits,
        "wave_b_train_meta_json": str(wb_meta_json),
        "pop_15": pop_15,
        "lp_15x15": lp15,
        "farm3_nash": f3_w_map,
        "m6_vs_farm3_nash": m6_vs_f3,
    }
    _mark_done(tag, info)
    return info


# =============================================================================
# CLI Entrypoint
# =============================================================================

def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Offside-Only Stage-2 Farming GPU Campaign Orchestrator")
    p.add_argument(
        "--stage",
        choices=("all", "2.1", "2.2a", "2.2b", "2.3_audit", "2.3_m6", "2.3_waveb"),
        default="all",
    )
    p.add_argument("--force-wave-b", action="store_true", help="Force Wave-B even if trigger condition is not met")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    sim_hash = _verify_env()
    _log(f"[PREFLIGHT] sim_hash={sim_hash} (VERIFIED) | stage={args.stage}")

    if args.stage in ("all", "2.1"):
        run_step_2_1(sim_hash)
    if args.stage in ("all", "2.2a"):
        run_step_2_2a(sim_hash)
    if args.stage in ("all", "2.2b"):
        run_step_2_2b(sim_hash)
    if args.stage in ("all", "2.3_audit"):
        run_step_2_3_audit(sim_hash)
    if args.stage in ("all", "2.3_m6"):
        run_step_2_3_m6(sim_hash)
    if args.stage in ("all", "2.3_waveb"):
        run_step_2_3_wave_b(sim_hash, force=bool(args.force_wave_b))

    _log(f"[CAMPAIGN STAGE '{args.stage}' FINISHED]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
