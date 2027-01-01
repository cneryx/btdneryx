"""
Phase-2 Counterfactual Search 2-Arm Matched-Compute A/B Orchestrator (`scripts/run_phase2_search_ab.py`).

Freezes the exact post-C13 16-opponent active pool & prior payoff JSON, trains Arm B
(Counterfactual Search + Soft-KL Distill, 400u, search_every=15) and Arm A (Pure-RL Control,
422u matched wall-clock + u400 matched PPO updates) sequentially off `main_c13.pt` with
identical `--seed 216601`, runs the full matched evaluation battery (`max_ticks=28000`) including
paired H2H, TRAIN_R14 + OOD25, Offside Full (9,800g), 16-opp frozen pool H2H, Critic & BRF/GZ
diagnostics + 160g Long-4 fork rollout, fresh `s2_cross`/`s3_rush` best-iterate exploitability
audit on BOTH arms, exact 4-gate promotion evaluation, and 66-map `btdb_live` verification.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl.map_partitions import OOD25, resolve_map_paths
from scripts.run_multimap_league import (
    BASE_PPO_FLAGS,
    EXPLOITER_PPO_FLAGS,
    LONG_ENDURANCE_MAPS,
    active_pool_entries,
    compute_main_prior_weights,
    run_h2h_pairs_chunked,
    summarize_multimap_eval,
    summarize_offside_eval,
    validate_training_pool,
    write_prior_payoff_json,
    _pool_threat_wrs,
)

PY_EXE = sys.executable
SEED_AB = 216601
INIT_CKPT_REL = "checkpoints_multimap_league/main_c13.pt"
SOURCE_POOL_REL = "checkpoints_multimap_league/pool"
STATE_JSON_REL = "logs/multimap_league/state.json"
FORK_STAGES_REL = "logs/multimap_league/fork_stages_multimap_brf_gz_c10.json"
LONG4_ARCHIVE_REL = "data/fork_archives/multimap_long4_brf_gz_ready_train.btdbarch"
AUDIT_SEEDS: Tuple[Tuple[str, str], ...] = (
    ("s2_cross", "checkpoints_offside_farm_s18/exp_farm18_cross/latest.pt"),
    ("s3_rush", "checkpoints_offside_farm_s18/offside_s18_rush_defender/ckpt_u500.pt"),
)
AUDIT_ITERATES: Tuple[int, ...] = (100, 200, 250)

_SEARCH_RE = re.compile(
    r"\[SEARCH U(?P<upd>\d+)\]\s+B=(?P<B>\d+)\s+K=(?P<K>\d+)\s+R=(?P<R>\d+)\s+H=(?P<H>\d+)\s+\|\s+"
    r"Q_spread=(?P<q_mean>[-+0-9.eE]+)\s+\(max\s+(?P<q_max>[-+0-9.eE]+)\)\s+\|\s+"
    r"KL\s+(?P<kl_b>[-+0-9.eE]+)->(?P<kl_a>[-+0-9.eE]+)\s+\|\s+"
    r"VF\s+(?P<vf_b>[-+0-9.eE]+)->(?P<vf_a>[-+0-9.eE]+)\s+\((?P<el>[0-9.]+)s\)"
)
_NAN_RE = re.compile(r"(?<![A-Za-z0-9_])(nan|inf|-inf)(?![A-Za-z0-9_])", re.IGNORECASE)


def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _log(msg: str, log_file: Optional[Path] = None) -> None:
    line = f"[{_utc_now()}][Phase2SearchAB] {msg}"
    print(line, flush=True)
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with open(log_file, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file():
        try:
            if os.path.samefile(src, dst):
                return
        except OSError:
            pass
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _run_cmd(cmd: Sequence[str], *, log_path: Optional[Path] = None, label: str = "") -> float:
    t0 = time.perf_counter()
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(f"\n[{_utc_now()}] CMD ({label}): {' '.join(cmd)}\n")
            fh.flush()
            proc = subprocess.run(list(cmd), cwd=str(REPO_ROOT), stdout=fh, stderr=subprocess.STDOUT)
    else:
        proc = subprocess.run(list(cmd), cwd=str(REPO_ROOT))
    elapsed = round(time.perf_counter() - t0, 2)
    if proc.returncode != 0:
        tail = ""
        if log_path and log_path.is_file():
            tail = "\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-30:])
        raise RuntimeError(f"Command failed ({label}, rc={proc.returncode}): {' '.join(cmd)}\n{tail}")
    return elapsed


def freeze_shared_inputs(
    *, frozen_pool_dir: Path, prior_payoff_path: Path, state_path: Path, src_pool_dir: Path, campaign_log: Path
) -> Tuple[Dict[str, Any], List[str]]:
    state = json.loads(state_path.read_text(encoding="utf-8"))
    src_pts = sorted(src_pool_dir.glob("*.pt"))
    if len(src_pts) != 16:
        raise RuntimeError(f"Expected exactly 16 .pt files in {src_pool_dir}, found {len(src_pts)}")
    frozen_pool_dir.mkdir(parents=True, exist_ok=True)
    wanted = {p.name for p in src_pts}
    for old in frozen_pool_dir.glob("*.pt"):
        if old.name not in wanted:
            old.unlink()
    for src in src_pts:
        _link_or_copy(src, frozen_pool_dir / src.name)
    frozen_names = sorted(p.stem for p in frozen_pool_dir.glob("*.pt"))
    active_names = sorted(active_pool_entries(state).keys())
    if frozen_names != active_names:
        raise RuntimeError(f"Frozen pool mismatch vs state.json active pool: {set(frozen_names) ^ set(active_names)}")

    w_pooled = compute_main_prior_weights(state, cycle=14, regime="pooled")
    w_off = compute_main_prior_weights(state, cycle=14, regime="offside")
    w_mm = compute_main_prior_weights(state, cycle=14, regime="multimap")
    threats = _pool_threat_wrs(state, regime="pooled")
    write_prior_payoff_json(
        frozen_pool_dir,
        w_pooled,
        prior_payoff_path,
        known_attacker_wrs=threats,
        weights_off=w_off,
        weights_mm=w_mm,
    )
    _log(
        f"Frozen 16-opp pool -> {frozen_pool_dir} | prior_payoff -> {prior_payoff_path} "
        f"(sum_off={sum(w_off.values()):.6f}, sum_mm={sum(w_mm.values()):.6f})",
        campaign_log,
    )
    return state, frozen_names


def build_common_arm_flags(
    *,
    slot_paths: Sequence[str],
    init_ckpt: Path,
    frozen_pool_dir: Path,
    prior_payoff_path: Path,
    fork_stages_path: Path,
    data_dir: str = "data",
) -> List[str]:
    return [
        PY_EXE, "-m", "rl.train_v5",
        "--data-dir", data_dir,
        "--map-paths", *list(slot_paths),
        "--init-ckpt", str(init_ckpt),
        "--league-dir", str(frozen_pool_dir),
        "--league-frac", "0.8462",
        "--payoff-json", str(prior_payoff_path),
        "--pfsp-mode", "nash_adapt",
        "--pfsp-k-sim", "8",
        "--pfsp-switch-every", "1",
        "--pfsp-offside-slots", "2",
        "--pfsp-continuous-severity",
        "--pfsp-nash-min-floor", "0.02",
        "--pfsp-nash-single-cap", "0.18",
        "--pfsp-nash-min-explore", "30",
        "--pfsp-offside-track",
        "--mode", "35",
        "--seed", str(SEED_AB),
        "--num-envs", "256",
        "--rollout-steps", "512",
        "--ppo-epochs", "2",
        "--minibatches", "8",
        "--lr", "8.0e-5",
        "--lr-end", "2.5e-5",
        "--critic-lr", "3.0e-4",
        "--ent-coef", "0.0014",
        "--ent-coef-end", "0.00035",
        "--sub-ent-mult", "0.05",
        "--critic-warmup-updates", "10",
        "--actor-adam-eps", "1e-7",
        "--clip-coef", "0.15",
        "--target-kl", "0.02",
        "--gamma", "1.0",
        "--gae-lambda", "0.996",
        "--kl-anchor-coef", "0.0",
        "--shaping", "0.0",
        "--max-ticks", "28000",
        "--map-summary-dim", "48",
        "--tower-encoder-mode", "decoupled_v1",
        "--decoupled-ptr-query",
        "--legal-target-cond",
        "--sim2real",
        "--wait1-only",
        "--disable-reserve",
        "--no-dual-selfplay",
        "--v4-league-frac", "0",
        "--allow-hash-mismatch",
        "--fork-stages-json", str(fork_stages_path),
        "--fork-match-map",
        "--fork-burnin", "4",
    ]


def parse_search_telemetry(train_log: Path) -> Dict[str, Any]:
    if not train_log.is_file():
        return {"rounds": [], "count": 0, "nan_lines": 0}
    text = train_log.read_text(encoding="utf-8", errors="replace")
    rounds: List[Dict[str, Any]] = []
    nan_lines = 0
    for line in text.splitlines():
        if _NAN_RE.search(line) and "nan_count" not in line.lower():
            nan_lines += 1
        m = _SEARCH_RE.search(line)
        if m:
            rounds.append({
                "upd": int(m.group("upd")),
                "B": int(m.group("B")),
                "K": int(m.group("K")),
                "R": int(m.group("R")),
                "H": int(m.group("H")),
                "q_spread_mean": float(m.group("q_mean")),
                "q_spread_max": float(m.group("q_max")),
                "kl_before": float(m.group("kl_b")),
                "kl_after": float(m.group("kl_a")),
                "vf_before": float(m.group("vf_b")),
                "vf_after": float(m.group("vf_a")),
                "elapsed_s": float(m.group("el")),
            })
    n = len(rounds)
    if n == 0:
        return {"rounds": [], "count": 0, "nan_lines": nan_lines}
    mean_q = sum(r["q_spread_mean"] for r in rounds) / n
    max_q = max(r["q_spread_max"] for r in rounds)
    mean_kl_b = sum(r["kl_before"] for r in rounds) / n
    mean_kl_a = sum(r["kl_after"] for r in rounds) / n
    mean_vf_b = sum(r["vf_before"] for r in rounds) / n
    mean_vf_a = sum(r["vf_after"] for r in rounds) / n
    tot_search_s = sum(r["elapsed_s"] for r in rounds)
    kl_improved_cnt = sum(1 for r in rounds if r["kl_after"] < r["kl_before"])
    vf_improved_cnt = sum(1 for r in rounds if r["vf_after"] <= r["vf_before"])
    return {
        "count": n,
        "nan_lines": nan_lines,
        "first_upd": rounds[0]["upd"],
        "last_upd": rounds[-1]["upd"],
        "q_spread_mean_avg": round(mean_q, 5),
        "q_spread_max_overall": round(max_q, 5),
        "kl_before_avg": round(mean_kl_b, 5),
        "kl_after_avg": round(mean_kl_a, 5),
        "kl_reduction_pct": round(100.0 * (mean_kl_b - mean_kl_a) / max(mean_kl_b, 1e-9), 2),
        "kl_improved_rounds": f"{kl_improved_cnt}/{n}",
        "vf_before_avg": round(mean_vf_b, 5),
        "vf_after_avg": round(mean_vf_a, 5),
        "vf_improved_rounds": f"{vf_improved_cnt}/{n}",
        "total_search_rollout_s": round(tot_search_s, 2),
        "mean_search_rollout_s": round(tot_search_s / n, 2),
        "rounds": rounds,
    }


def count_nan_lines(train_log: Path) -> int:
    if not train_log.is_file():
        return -1
    cnt = 0
    for line in train_log.read_text(encoding="utf-8", errors="replace").splitlines():
        if _NAN_RE.search(line) and "nan_count" not in line.lower():
            cnt += 1
    return cnt


def _extract_offside_details(off_json: Mapping[str, Any]) -> Dict[str, Any]:
    base = summarize_offside_eval(off_json)
    mods = off_json.get("modules") or {}
    m1_full = (mods.get("m1_farming_telemetry") or {}).get("pooled_full_games") or {}
    m2 = mods.get("m2_bot_combat") or {}
    m3 = mods.get("m3_v4_suite") or {}
    m4 = mods.get("m4_v5_gauntlet") or {}
    m5 = mods.get("m5_late_forks") or {}
    t2_checks = {c["key"]: c for c in ((off_json.get("gates") or {}).get("tier2_stretch") or {}).get("checks", [])}
    m5_keys = ("m5_v5_randlock_wr_min", "m5_c3_t256_wr_min", "m5_r16_s6_ref_wr_min")
    m5_passed = sum(1 for k in m5_keys if (t2_checks.get(k) or {}).get("passed", False))
    m5_wrs = {k: float((t2_checks.get(k) or {}).get("actual", 0.0)) for k in m5_keys}
    g10 = m2.get("gauntlet_10bot") or {}
    base.update({
        "dfa_ref_wdl": f"{(m2.get('dfa_ref') or {}).get('wins', 0)}-{(m2.get('dfa_ref') or {}).get('draws', 0)}-{(m2.get('dfa_ref') or {}).get('losses', 0)}",
        "r13_punisher_wdl": f"{(m2.get('r13_punisher') or {}).get('wins', 0)}-{(m2.get('r13_punisher') or {}).get('draws', 0)}-{(m2.get('r13_punisher') or {}).get('losses', 0)}",
        "m2_10bot_macro_wr": float(g10.get("macro_wr_pct", 0.0)),
        "m2_10bot_worst_wr": float(g10.get("worst_bot_wr_pct", 0.0)),
        "m2_10bot_worst_bot": str(g10.get("worst_bot", "")),
        "m3a_farmers_wr": float(m3.get("v4_farmers_mean_score_pct", 0.0)),
        "m3b_rushers_wr": float(m3.get("v4_rushers_mean_score_pct", 0.0)),
        "m4_worst_member": str(m4.get("worst_member", "")),
        "m4_worst_wr": float(m4.get("worst_member_score_pct", 0.0)),
        "m4_max_abs_skew_pp": float(m4.get("max_abs_seat_skew_pp", 0.0)),
        "m5_passed_count": m5_passed,
        "m5_all_3_pass": (m5_passed == 3),
        "m5_wrs": m5_wrs,
        "m5_mean_abs_skew_pp": float(m5.get("mean_abs_seat_skew_pp", 0.0)),
        "w01_11": float(m1_full.get("upg_f_wasted_01_11", 0.0) or 0.0),
        "w21_31": float(m1_full.get("upg_f_wasted_21_31", 0.0) or 0.0),
        "stranded_x1_pct": round(100.0 * float(m1_full.get("stranded_x1_frac", 0.0) or 0.0), 1),
        "upg_20_to_30": float(m1_full.get("upg_f_20_30", 0.0) or 0.0),
        "vb_x2": float(m1_full.get("upg_f_vb_x2", 0.0) or 0.0),
        "bank_x3": float(m1_full.get("upg_f_bank_x3", 0.0) or 0.0),
    })
    return base


# =============================================================================
# Isolated Critic & BRF/GZ/Long-4 Diagnostics Worker (`--diag-worker-json`)
# =============================================================================

def run_diag_worker(job_json_path: Path) -> int:
    import numpy as np
    import torch
    import btdb_env
    from rl.cand_map_summary import build_cand_map_summary
    from rl.train_v5 import (
        NUM_TOWER_SLOTS,
        OWN_TOWERS_START,
        TOWER_FEAT_DIM,
        V5_NUM_PTR_TYPES,
        V5_NUM_TYPES,
        V5_OBS_DIM,
        V5_ORACLE_K_DEFAULT,
        V5_PTR_TYPE_START,
        _make_bit_masks_24,
        _make_bit_masks_64,
        act_v5_batch,
        apply_sim2real_obs_mask,
        build_sim2real_obs_mask,
        load_v5_model,
    )
    from scripts.build_fork_archive import load_fork_archive
    from scripts.eval_v5_scoreboard import wilson_ci
    from scripts.probe_stage10_critic_dv import (
        BOT_MODE_DFA_REF,
        OFFSIDE_MAP,
        _bootstrap_mean_ci,
        _get_cash_from_obs,
        _recompute_own_farm_econ_tail,
        _set_cash_in_obs,
        harvest_real_offside_states,
        run_gate4_counterfactual_dv_probe,
    )

    spec = json.loads(job_json_path.read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpts: Dict[str, str] = dict(spec["checkpoints"])
    data_dir = str(spec.get("data_dir", "data"))
    long4_arch_path = str(spec.get("long4_archive", LONG4_ARCHIVE_REL))

    models: Dict[str, Any] = {}
    for nm, p_str in ckpts.items():
        m, _ = load_v5_model(p_str, device, allow_hash_mismatch=True)
        models[nm] = m.to(device=device, dtype=torch.float32).eval()

    rollout_key = "main_c13" if "main_c13" in models else next(iter(models.keys()))
    rollout_model = models[rollout_key]

    # 1. Offside A_pre20 (400 real states) counterfactual critic dV
    harvested_pre20 = harvest_real_offside_states(
        rollout_model, models, target_n=400, device=device, seed=216610
    )
    check1_pre20 = run_gate4_counterfactual_dv_probe(
        models, harvested_pre20, device=device, n_boot=3000
    )

    # 1b. Offside R7 (200 real R7 states) x-0 -> x-1 critic dV
    @torch.no_grad()
    def _harvest_r7_states(target_n: int = 200, seed: int = 216620) -> Dict[str, Any]:
        B = 64
        env = btdb_env.VecOffsideEnv(
            data_dir, B, 6, 12000, BOT_MODE_DFA_REF, 0.0, False, [OFFSIDE_MAP], 0, True, False, seed
        )
        env.set_disable_reserve(True)
        env.set_wait1_only(True)
        cf_np, cxy_np = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
        cf_g = torch.from_numpy(cf_np).to(device=device, dtype=torch.float32)
        cxy_g = torch.from_numpy(cxy_np).to(device=device, dtype=torch.float32)
        ms_g = build_cand_map_summary(cf_g).to(device=device, dtype=torch.float32)
        ok_g = rollout_model.encode_oracle_static_keys(cf_g)
        bm64, bm24 = _make_bit_masks_64(device), _make_bit_masks_24(device)
        s2r = build_sim2real_obs_mask(V5_OBS_DIM, device, torch.float32)

        obs_u16 = np.empty((B, V5_OBS_DIM), dtype=np.uint16)
        tm_np = np.empty((B, V5_NUM_TYPES), dtype=np.bool_)
        pm_np = np.empty((B, V5_NUM_PTR_TYPES), dtype=np.uint32)
        pb_np = np.empty((B, 3, 2), dtype=np.uint64)
        mi_np = np.zeros((B,), dtype=np.int64)
        rew_np, done_np = np.empty((B,), np.float32), np.empty((B,), np.float32)
        rnd_np, win_np = np.empty((B,), np.int32), np.empty((B,), np.int32)
        aw_np, dt_np = np.ones((B,), np.uint8), np.ones((B,), np.uint8)
        z_a2 = np.zeros((B,), dtype=np.int64)

        env.reset_v5_into_bf16(obs_u16, tm_np, pm_np, place_mode="oracle_ptr", cand_bits_p0=pb_np, map_ids=mi_np)
        h_act = rollout_model.init_hidden(B, device, dtype=torch.float32)
        hcs = {k: m.init_critic_hidden(B, device, dtype=torch.float32) for k, m in models.items()}

        out_obs: List[np.ndarray] = []
        out_fslot: List[int] = []
        out_hcs: Dict[str, List[torch.Tensor]] = {k: [] for k in models}
        last_cap = np.full((B,), -999, dtype=np.int32)

        for st_i in range(2500):
            if len(out_obs) >= target_n:
                break
            obs_f32 = (obs_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
            obs_g = torch.from_numpy(obs_f32).to(device=device, dtype=torch.float32)
            obs_act_g = apply_sim2real_obs_mask(obs_g, s2r)
            mi_g = torch.from_numpy(mi_np).to(device=device)
            ms_step = ms_g.index_select(0, mi_g)
            tw_all = obs_f32[:, OWN_TOWERS_START : OWN_TOWERS_START + NUM_TOWER_SLOTS * TOWER_FEAT_DIM].reshape(
                B, NUM_TOWER_SLOTS, TOWER_FEAT_DIM
            )
            for i in range(B):
                if len(out_obs) >= target_n:
                    break
                if st_i - int(last_cap[i]) < 8:
                    continue
                if int(round(float(obs_f32[i, 0]) * 40.0)) != 7:
                    continue
                if _get_cash_from_obs(obs_f32[i]) < 250.0:
                    continue
                tw_i = tw_all[i]
                f_idx = np.flatnonzero((tw_i[:, 0] > 0.5) & (tw_i[:, 2] > 0.5))
                if f_idx.size == 0:
                    continue
                out_obs.append(obs_f32[i].copy())
                out_fslot.append(int(f_idx[0]))
                for k in models:
                    out_hcs[k].append(hcs[k][:, i : i + 1, :].detach().cpu().clone())
                last_cap[i] = st_i

            tm_g = torch.from_numpy(tm_np).to(device=device)
            tm_g[:, 18:24] = False
            tm_g[:, 1:3] = False
            pm_g = torch.from_numpy(pm_np.view(np.int32)).to(device=device)
            pb_g = torch.from_numpy(pb_np.view(np.int64)).to(device=device)
            out_a = act_v5_batch(
                model=rollout_model, env=env, player_idx=0, env_indices_np=None,
                obs_actor_gpu=obs_act_g, obs_priv_gpu=None, tmask_gpu=tm_g, pmask_gpu=pm_g,
                place_bits_gpu=pb_g, map_ids_gpu=mi_g, awake_mask_gpu=None, awake_mask_cpu=None,
                h=h_act, hc=None, bit_masks_64=bm64, bit_masks_24=bm24, bit_masks_16=None,
                oracle_static_keys=ok_g, oracle_cand_xy=cxy_g, static_map_grid=None,
                z_gpu=None, greedy=False, compute_logp=False, amp_dtype=torch.float32, map_summaries=ms_g,
            )
            h_act = out_a["h"]
            for k, cm in models.items():
                ms_c = ms_step if cm.map_summary_dim > 0 else None
                _, hcs[k] = cm.forward_critic_step(obs_g, hcs[k], z=None, map_summary=ms_c)
            env.step_v5_into_bf16(
                out_a["at_np"], out_a["arg1_np"], z_a2, None, None, None,
                obs_u16, tm_np, pm_np, rew_np, done_np, rnd_np, win_np, aw_np, dt_np,
                place_mode="oracle_ptr", cand_bits_p0=pb_np, map_ids=mi_np,
            )
            d_b = done_np > 0.5
            if d_b.any():
                d_g = torch.from_numpy(d_b).to(device=device)
                h_act[:, d_g, :] = 0.0
                for k in models:
                    hcs[k][:, d_g, :] = 0.0
        return {
            "obs": np.stack(out_obs, axis=0),
            "farm_slot": np.asarray(out_fslot, dtype=np.int32),
            "hcs": {k: torch.cat(v, dim=1) for k, v in out_hcs.items()},
            "map_summary_1": ms_g[0:1].detach().cpu(),
        }

    r7_data = _harvest_r7_states(target_n=200, seed=216620)
    r7_obs, r7_slots = r7_data["obs"], r7_data["farm_slot"]
    n_r7 = int(r7_obs.shape[0])
    ms_r7 = r7_data["map_summary_1"].to(device=device, dtype=torch.float32).expand(n_r7, -1)
    check1b_r7: Dict[str, Any] = {}
    with torch.no_grad():
        for spec_i, (rname, p1_tier) in enumerate((("r7_00_to_01", 0), ("r7_10_to_11", 1), ("r7_20_to_21", 2))):
            o_pre = r7_obs.copy()
            o_post = r7_obs.copy()
            for i in range(n_r7):
                off = OWN_TOWERS_START + int(r7_slots[i]) * TOWER_FEAT_DIM
                for arr, p2_t in ((o_pre, 0), (o_post, 1)):
                    arr[i, off + 0] = 1.0
                    arr[i, off + 1] = 0.0
                    arr[i, off + 2] = 1.0
                    arr[i, off + 3] = 0.0
                    arr[i, off + 6] = p1_tier * 0.25
                    arr[i, off + 7] = p2_t * 0.25
                    arr[i, off + 10] = 0.0
                c_pre = max(_get_cash_from_obs(o_pre[i]), 500.0)
                _set_cash_in_obs(o_pre[i], c_pre)
                _set_cash_in_obs(o_post[i], max(0.0, c_pre - 250.0))
                _recompute_own_farm_econ_tail(o_pre[i])
                _recompute_own_farm_econ_tail(o_post[i])
            pre_g = torch.from_numpy(o_pre).to(device=device, dtype=torch.float32)
            post_g = torch.from_numpy(o_post).to(device=device, dtype=torch.float32)
            per_m: Dict[str, Any] = {}
            for mk, cm in models.items():
                hc_k = r7_data["hcs"][mk].to(device=device, dtype=torch.float32)
                ms_u = ms_r7 if cm.map_summary_dim > 0 else None
                vp = cm.value_from_raw(cm.forward_critic_step(pre_g, hc_k, z=None, map_summary=ms_u)[0]).cpu().numpy()
                vq = cm.value_from_raw(cm.forward_critic_step(post_g, hc_k, z=None, map_summary=ms_u)[0]).cpu().numpy()
                per_m[mk] = {"dV_net": _bootstrap_mean_ci(vq - vp, n_boot=3000, seed=31001 + spec_i)}
            check1b_r7[rname] = {"n": n_r7, "models": per_m}

    # 1c & 2. Mondrian cash-ready critic dV (3-0->4-0 BRF & 0-3->0-4 GZ) + 500-snap action-prob probe
    snaps_all, _ = load_fork_archive(long4_arch_path)
    mond_snaps = [s for s in snaps_all if str(getattr(s, "map_slug", "")) == "mondrian"]
    n_m = len(mond_snaps)
    mond_map = resolve_map_paths(["mondrian"], maps_dir=str(Path(data_dir) / "maps"))[0]
    env_m = btdb_env.VecOffsideEnv(data_dir, 1, 6, 42000, BOT_MODE_DFA_REF, 0.0, False, [mond_map], 0, True, False, 216630)
    env_m.set_disable_reserve(True)
    env_m.set_wait1_only(True)
    cf_m, _ = env_m.v5_oracle_table(V5_ORACLE_K_DEFAULT)
    ms_m1 = build_cand_map_summary(torch.from_numpy(cf_m).to(device=device, dtype=torch.float32)).to(device=device, dtype=torch.float32)

    m_obs_list: List[np.ndarray] = []
    m_tm_list: List[np.ndarray] = []
    m_pm_list: List[np.ndarray] = []
    o1 = np.empty((1, V5_OBS_DIM), np.uint16)
    tm1 = np.empty((1, V5_NUM_TYPES), np.bool_)
    pm1 = np.empty((1, V5_NUM_PTR_TYPES), np.uint32)
    pb1 = np.empty((1, 3, 2), np.uint64)
    mi1 = np.zeros((1,), np.int64)
    for sn in mond_snaps:
        env_m.restore_env(0, sn)
        env_m.extract_obs_v5_into_bf16(o1, tm1, pm1, place_mode="oracle_ptr", cand_bits_p0=pb1, map_ids=mi1)
        m_obs_list.append(((o1[0].astype(np.uint32) << np.uint32(16)).view(np.float32)).copy())
        m_tm_list.append(tm1[0].copy())
        m_pm_list.append(pm1[0].copy())

    m_obs = np.stack(m_obs_list, axis=0)
    m_tm = np.stack(m_tm_list, axis=0)
    m_tm[:, 18:24] = False
    m_tm[:, 1:3] = False
    m_pm = np.stack(m_pm_list, axis=0)
    tw_m = m_obs[:, OWN_TOWERS_START : OWN_TOWERS_START + NUM_TOWER_SLOTS * TOWER_FEAT_DIM].reshape(
        n_m, NUM_TOWER_SLOTS, TOWER_FEAT_DIM
    )
    bits24 = (np.uint32(1) << np.arange(24, dtype=np.uint32))[None, :]
    pm_p1_b = (m_pm[:, 0:1] & bits24) != 0  # UpgradeP1 legal slots
    pm_p2_b = (m_pm[:, 1:2] & bits24) != 0  # UpgradeP2 legal slots

    pres_m = tw_m[:, :, 0] > 0.5
    farm_m = pres_m & (tw_m[:, :, 2] > 0.5)
    ace_m = pres_m & (tw_m[:, :, 3] > 0.5)
    p1_m = np.rint(tw_m[:, :, 6] * 4.0).astype(np.int32)
    p2_m = np.rint(tw_m[:, :, 7] * 4.0).astype(np.int32)

    brf30_slot_mask = farm_m & (p1_m == 3) & pm_p1_b & m_tm[:, 6:7]
    gz03_slot_mask = ace_m & (p2_m == 3) & pm_p2_b & m_tm[:, 7:8]
    brf4x_slot_mask = farm_m & (p1_m == 4) & (p2_m < 2) & pm_p2_b & m_tm[:, 7:8]

    idx_brf30 = np.flatnonzero(brf30_slot_mask.any(axis=1))
    idx_gz03 = np.flatnonzero(gz03_slot_mask.any(axis=1))
    idx_brf4x = np.flatnonzero(brf4x_slot_mask.any(axis=1))

    # 1c: Mondrian critic dV on up to 100 BRF 3-0->4-0 and all GZ 0-3->0-4 cash-ready states
    idx_brf30_dv = idx_brf30[:100]
    check1c: Dict[str, Any] = {}
    with torch.no_grad():
        for cname, idxs, smask, kind, post_p1, post_p2, cost in (
            ("brf_30_to_40", idx_brf30_dv, brf30_slot_mask, "farm", 4, None, 12500.0),
            ("gz_03_to_04", idx_gz03, gz03_slot_mask, "ace", None, 4, 14000.0),
        ):
            n_c = int(idxs.size)
            if n_c == 0:
                check1c[cname] = {"n": 0, "models": {}}
                continue
            o_pre = m_obs[idxs].copy()
            o_net = m_obs[idxs].copy()
            o_grs = m_obs[idxs].copy()
            for j, si in enumerate(idxs):
                sl = int(np.flatnonzero(smask[si])[0])
                off = OWN_TOWERS_START + sl * TOWER_FEAT_DIM
                for arr in (o_net, o_grs):
                    if post_p1 is not None:
                        arr[j, off + 6] = post_p1 * 0.25
                    if post_p2 is not None:
                        arr[j, off + 7] = post_p2 * 0.25
                c_pre = max(_get_cash_from_obs(o_pre[j]), cost + 250.0)
                _set_cash_in_obs(o_pre[j], c_pre)
                _set_cash_in_obs(o_net[j], max(0.0, c_pre - cost))
                _set_cash_in_obs(o_grs[j], c_pre)
                if kind == "farm":
                    _recompute_own_farm_econ_tail(o_pre[j])
                    _recompute_own_farm_econ_tail(o_net[j])
                    _recompute_own_farm_econ_tail(o_grs[j])
            pre_g = torch.from_numpy(o_pre).to(device=device, dtype=torch.float32)
            net_g = torch.from_numpy(o_net).to(device=device, dtype=torch.float32)
            grs_g = torch.from_numpy(o_grs).to(device=device, dtype=torch.float32)
            ms_c = ms_m1.expand(n_c, -1)
            per_m = {}
            for mk, cm in models.items():
                hc0 = cm.init_critic_hidden(n_c, device, dtype=torch.float32)
                ms_u = ms_c if cm.map_summary_dim > 0 else None
                vp = cm.value_from_raw(cm.forward_critic_step(pre_g, hc0, z=None, map_summary=ms_u)[0]).cpu().numpy()
                vn = cm.value_from_raw(cm.forward_critic_step(net_g, hc0, z=None, map_summary=ms_u)[0]).cpu().numpy()
                vg = cm.value_from_raw(cm.forward_critic_step(grs_g, hc0, z=None, map_summary=ms_u)[0]).cpu().numpy()
                per_m[mk] = {
                    "dV_net": _bootstrap_mean_ci(vn - vp, n_boot=3000, seed=41001),
                    "dV_gross": _bootstrap_mean_ci(vg - vp, n_boot=3000, seed=41002),
                }
            check1c[cname] = {"n": n_c, "models": per_m}

    # 2: Mondrian 500-snap cash-ready action-prob probe
    s2r_f32 = build_sim2real_obs_mask(V5_OBS_DIM, device, torch.float32)
    m_obs_g = torch.from_numpy(m_obs).to(device=device, dtype=torch.float32)
    m_obs_act = apply_sim2real_obs_mask(m_obs_g, s2r_f32)
    m_tm_g = torch.from_numpy(m_tm).to(device=device)
    m_pm_g = torch.from_numpy(m_pm.view(np.int32)).to(device=device)
    bm24 = _make_bit_masks_24(device)
    m_pm_p12_bool = ((m_pm_g[:, :2].unsqueeze(-1) & bm24.view(1, 1, 24)) != 0)
    ms_all_m = ms_m1.expand(n_m, -1)

    check2_models: Dict[str, Any] = {}
    with torch.no_grad():
        for mk, cm in models.items():
            h0 = cm.init_hidden(n_m, device, dtype=torch.float32)
            hc0 = cm.init_critic_hidden(n_m, device, dtype=torch.float32)
            ms_u = ms_all_m if cm.map_summary_dim > 0 else None
            pm_cond = m_pm_p12_bool if bool(getattr(cm, "legal_target_cond", False)) else None
            if pm_cond is not None:
                tl, ho, _ = cm.forward_actor_step(m_obs_act, h0, z=None, map_summary=ms_u, ptr_mask=pm_cond)
            else:
                tl, ho, _ = cm.forward_actor_step(m_obs_act, h0, z=None, map_summary=ms_u)
            rv, _ = cm.forward_critic_step(m_obs_g, hc0, z=None, map_summary=ms_u)
            v_arr = cm.value_from_raw(rv).cpu().numpy()
            tl_m = tl.masked_fill(~m_tm_g, -1e9)
            p_type = torch.softmax(tl_m, dim=-1).cpu().numpy()

            def _probe_group(idxs: np.ndarray, act_idx: int, verb_idx: int, tgt_mask: np.ndarray, legal_mask: np.ndarray) -> Dict[str, Any]:
                if idxs.size == 0:
                    return {"n_legal": 0, "p_type_pct": 0.0, "p_ptr_given_type_pct": 0.0, "joint_p_pct": 0.0, "p_wait1_pct": 0.0}
                idx_t = torch.from_numpy(idxs).to(device=device, dtype=torch.long)
                vt = torch.full((idxs.size,), verb_idx, device=device, dtype=torch.long)
                pl = cm.tower_ptr_logits(ho.index_select(0, idx_t), m_obs_act.index_select(0, idx_t), vt)
                lm_g = torch.from_numpy(legal_mask[idxs]).to(device=device)
                pl_m = pl.masked_fill(~lm_g, -1e9)
                p_ptr = torch.softmax(pl_m, dim=-1).cpu().numpy()
                p_tgt = (p_ptr * tgt_mask[idxs].astype(np.float32)).sum(axis=1)
                pt = p_type[idxs, act_idx]
                pw = p_type[idxs, 0]
                return {
                    "n_legal": int(idxs.size),
                    "p_type_pct": round(100.0 * float(pt.mean()), 4),
                    "p_ptr_given_type_pct": round(100.0 * float(p_tgt.mean()), 4),
                    "joint_p_pct": round(100.0 * float((pt * p_tgt).mean()), 4),
                    "p_wait1_pct": round(100.0 * float(pw.mean()), 4),
                }

            check2_models[mk] = {
                "brf_30_to_40": _probe_group(idx_brf30, 6, 0, brf30_slot_mask, pm_p1_b),
                "gz_03_to_04": _probe_group(idx_gz03, 7, 1, gz03_slot_mask, pm_p2_b),
                "brf_4x_to_42": _probe_group(idx_brf4x, 7, 1, brf4x_slot_mask, pm_p2_b),
                "critic_v_mean": round(float(v_arr.mean()), 6),
                "critic_v_std": round(float(v_arr.std()), 6),
            }

    # 4. 160g Live Long-4 cash-ready fork rollout vs DfaRef (mode=26, max_ticks=42000)
    # Stratified 40 snaps per map across LONG_ENDURANCE_MAPS
    long4_maps = resolve_map_paths(LONG_ENDURANCE_MAPS, maps_dir=str(Path(data_dir) / "maps"))
    by_slug: Dict[str, List[Any]] = {s: [] for s in LONG_ENDURANCE_MAPS}
    for sn in snaps_all:
        sl = str(getattr(sn, "map_slug", ""))
        if sl in by_slug:
            by_slug[sl].append(sn)
    rng_s = np.random.default_rng(216640)
    sel_by_slug: Dict[str, List[Any]] = {}
    for sl in LONG_ENDURANCE_MAPS:
        pool_s = by_slug[sl]
        pick = rng_s.choice(len(pool_s), size=min(40, len(pool_s)), replace=False)
        sel_by_slug[sl] = [pool_s[int(i)] for i in pick]

    def _count_42_and_gz(obs_f32: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        tw = obs_f32[:, OWN_TOWERS_START : OWN_TOWERS_START + NUM_TOWER_SLOTS * TOWER_FEAT_DIM].reshape(
            -1, NUM_TOWER_SLOTS, TOWER_FEAT_DIM
        )
        pres = tw[:, :, 0] > 0.5
        is_f = pres & (tw[:, :, 2] > 0.5)
        is_a = pres & (tw[:, :, 3] > 0.5)
        p1 = np.rint(tw[:, :, 6] * 4.0).astype(np.int32)
        p2 = np.rint(tw[:, :, 7] * 4.0).astype(np.int32)
        return (is_f & (p1 >= 4) & (p2 >= 2)).sum(axis=1), (is_a & (p2 >= 4)).sum(axis=1)

    bm64 = _make_bit_masks_64(device)
    check4_models: Dict[str, Any] = {}
    with torch.no_grad():
        for mk, cm in models.items():
            wins, draws, losses = 0, 0, 0
            end_rnds: List[int] = []
            net_brf_list: List[int] = []
            net_gz_list: List[int] = []
            for m_i, sl in enumerate(LONG_ENDURANCE_MAPS):
                sn_list = sel_by_slug[sl]
                B = len(sn_list)
                mp = long4_maps[m_i]
                env_l = btdb_env.VecOffsideEnv(
                    data_dir, B, 6, 42000, BOT_MODE_DFA_REF, 0.0, False, [mp], 0, True, False, 216650 + m_i * 17
                )
                env_l.set_disable_reserve(True)
                env_l.set_wait1_only(True)
                cf_l, cxy_l = env_l.v5_oracle_table(V5_ORACLE_K_DEFAULT)
                cf_g = torch.from_numpy(cf_l).to(device=device, dtype=torch.float32)
                cxy_g = torch.from_numpy(cxy_l).to(device=device, dtype=torch.float32)
                ms_l = build_cand_map_summary(cf_g).to(device=device, dtype=torch.float32)
                ok_l = cm.encode_oracle_static_keys(cf_g)

                obs_u16 = np.empty((B, V5_OBS_DIM), np.uint16)
                tm_np = np.empty((B, V5_NUM_TYPES), np.bool_)
                pm_np = np.empty((B, V5_NUM_PTR_TYPES), np.uint32)
                pb_np = np.empty((B, 3, 2), np.uint64)
                mi_np = np.zeros((B,), np.int64)
                rew_np, done_np = np.empty((B,), np.float32), np.empty((B,), np.float32)
                rnd_np, win_np = np.empty((B,), np.int32), np.empty((B,), np.int32)
                aw_np, dt_np = np.ones((B,), np.uint8), np.ones((B,), np.uint8)
                z_a2 = np.zeros((B,), np.int64)

                for i, sn in enumerate(sn_list):
                    env_l.restore_env(i, sn)
                env_l.extract_obs_v5_into_bf16(obs_u16, tm_np, pm_np, place_mode="oracle_ptr", cand_bits_p0=pb_np, map_ids=mi_np)
                obs0_f = (obs_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
                init_brf, init_gz = _count_42_and_gz(obs0_f)
                max_brf = init_brf.copy()
                max_gz = init_gz.copy()

                h_l = cm.init_hidden(B, device, dtype=torch.float32)
                finished = np.zeros((B,), dtype=np.bool_)
                for _ in range(42000 // 6 + 16):
                    if finished.all():
                        break
                    obs_f = (obs_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
                    cur_brf, cur_gz = _count_42_and_gz(obs_f)
                    active = ~finished
                    max_brf = np.where(active, np.maximum(max_brf, cur_brf), max_brf)
                    max_gz = np.where(active, np.maximum(max_gz, cur_gz), max_gz)

                    obs_g = torch.from_numpy(obs_f).to(device=device, dtype=torch.float32)
                    obs_act = apply_sim2real_obs_mask(obs_g, s2r_f32)
                    tm_g = torch.from_numpy(tm_np).to(device=device)
                    tm_g[:, 18:24] = False
                    tm_g[:, 1:3] = False
                    pm_g = torch.from_numpy(pm_np.view(np.int32)).to(device=device)
                    pb_g = torch.from_numpy(pb_np.view(np.int64)).to(device=device)
                    mi_g = torch.from_numpy(mi_np).to(device=device)
                    out_a = act_v5_batch(
                        model=cm, env=env_l, player_idx=0, env_indices_np=None,
                        obs_actor_gpu=obs_act, obs_priv_gpu=None, tmask_gpu=tm_g, pmask_gpu=pm_g,
                        place_bits_gpu=pb_g, map_ids_gpu=mi_g, awake_mask_gpu=None, awake_mask_cpu=None,
                        h=h_l, hc=None, bit_masks_64=bm64, bit_masks_24=bm24, bit_masks_16=None,
                        oracle_static_keys=ok_l, oracle_cand_xy=cxy_g, static_map_grid=None,
                        z_gpu=None, greedy=False, compute_logp=False, amp_dtype=torch.float32, map_summaries=ms_l,
                    )
                    h_l = out_a["h"]
                    env_l.step_v5_into_bf16(
                        out_a["at_np"], out_a["arg1_np"], z_a2, None, None, None,
                        obs_u16, tm_np, pm_np, rew_np, done_np, rnd_np, win_np, aw_np, dt_np,
                        place_mode="oracle_ptr", cand_bits_p0=pb_np, map_ids=mi_np,
                    )
                    jd = (done_np > 0.5) & (~finished)
                    if jd.any():
                        for idx_j in np.flatnonzero(jd):
                            finished[idx_j] = True
                            end_rnds.append(int(rnd_np[idx_j]))
                            net_brf_list.append(int(max(0, max_brf[idx_j] - init_brf[idx_j])))
                            net_gz_list.append(int(max(0, max_gz[idx_j] - init_gz[idx_j])))
                            if win_np[idx_j] > 0:
                                wins += 1
                            elif win_np[idx_j] < 0:
                                losses += 1
                            else:
                                draws += 1
                        d_g = torch.from_numpy(done_np > 0.5).to(device=device)
                        h_l[:, d_g, :] = 0.0

            tot = wins + draws + losses
            wr, lo, hi = wilson_ci(wins + 0.5 * draws, tot)
            check4_models[mk] = {
                "games": tot,
                "wdl": f"{wins}-{draws}-{losses}",
                "wr_pct": round(100.0 * wr, 2),
                "wilson_ci95_pct": [round(100.0 * lo, 2), round(100.0 * hi, 2)],
                "avg_round": round(float(np.mean(end_rnds)), 2) if end_rnds else 0.0,
                "net_new_42_brf_per_game": round(float(np.mean(net_brf_list)), 4) if net_brf_list else 0.0,
                "net_new_gz_per_game": round(float(np.mean(net_gz_list)), 4) if net_gz_list else 0.0,
            }

    payload = {
        "schema": "v5_phase2_ab_diagnostics_v1",
        "timestamp_utc": _utc_now(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "device": str(device),
        "checkpoints": ckpts,
        "check1_critic_dv_offside": check1_pre20,
        "check1b_offside_r7_x0_to_x1_dv": check1b_r7,
        "check1c_mondrian_brf30_gz03_critic_dv": check1c,
        "check2_mondrian_cash_ready_action_probe": {
            "archive": long4_arch_path,
            "map_slug": "mondrian",
            "n_map_snaps": n_m,
            "models": check2_models,
        },
        "check4_live_long4_ready_fork_rollout_160g": {
            "archive": long4_arch_path,
            "games": 160,
            "max_ticks": 42000,
            "models": check4_models,
        },
    }
    _write_json_atomic(Path(spec["out_json"]), payload)
    return 0


# =============================================================================
# Exact 4-Gate Promotion Rule Evaluator
# =============================================================================

def evaluate_4_gates(summary: Mapping[str, Any]) -> Dict[str, Any]:
    h2h = summary["direct_h2h"]
    b_vs_a422_mm = h2h["B_u400_vs_A_u422_mm24"]
    b_vs_a422_off = h2h["B_u400_vs_A_u422_off"]
    b_vs_a422_ood = h2h["B_u400_vs_A_u422_ood25"]
    b_vs_a400_mm = h2h["B_u400_vs_A_u400_mm24"]

    ci_mm = b_vs_a422_mm.get("paired_ci95_pct") or [0.0, 0.0]
    g1_primary = (float(b_vs_a422_mm["wr_pct"]) >= 52.0 and float(ci_mm[0]) > 50.0)
    pooled_24_off = 0.5 * (float(b_vs_a422_mm["wr_pct"]) + float(b_vs_a422_off["wr_pct"]))
    g1_alt = (
        float(b_vs_a422_mm["wr_pct"]) >= 50.0
        and float(b_vs_a422_off["wr_pct"]) >= 50.0
        and pooled_24_off >= 52.5
    )
    g1_floors = (
        float(b_vs_a422_off["wr_pct"]) >= 48.0
        and float(b_vs_a422_ood["wr_pct"]) >= 48.0
        and float(b_vs_a400_mm["wr_pct"]) >= 52.0
    )
    gate1_pass = bool((g1_primary or g1_alt) and g1_floors)

    pool_a = summary["frozen_pool_h2h"]["arm_a_u422"]
    pool_b = summary["frozen_pool_h2h"]["arm_b_u400"]
    aud_a = summary["exploitability_audit"]["arm_a_u422"]
    aud_b = summary["exploitability_audit"]["arm_b_u400"]

    g2_known = (
        float(pool_b["offside_max_wr"]) <= 68.0
        and float(pool_b["offside_max_wr"]) <= float(pool_a["offside_max_wr"]) + 2.0
    )
    g2_fresh_mm = (
        float(aud_b["mm24_worst_wr"]) <= 68.0
        and float(aud_b["mm24_mean_wr"]) <= float(aud_a["mm24_mean_wr"]) + 2.0
    )
    g2_fresh_off = float(aud_b["offside_mean_wr"]) <= float(aud_a["offside_mean_wr"]) + 2.0
    gate2_pass = bool(g2_known and g2_fresh_mm and g2_fresh_off)

    mm_a = summary["multimap_eval"]["arm_a_u422"]
    mm_b = summary["multimap_eval"]["arm_b_u400"]
    off_b = summary["offside_eval"]["arm_b_u400"]

    g3_train = (float(mm_b["train_r14_mean_wr"]) >= 96.5 and float(mm_b["train_r14_worst_wr"]) >= 88.0)
    g3_ood = (
        float(mm_b["ood25_mean_wr"]) >= 92.5
        and float(mm_b["ood25_mean_wr"]) >= float(mm_a["ood25_mean_wr"]) - 1.5
    )
    g3_off = (
        float(off_b["dfa_ref_wr"]) >= 97.0
        and float(off_b["r13_punisher_wr"]) >= 96.0
        and float(off_b["m4_mean_wr"]) >= 88.0
        and float(off_b["m4_worst_wr"]) >= 75.0
        and bool(off_b["m5_all_3_pass"])
    )
    gate3_pass = bool(g3_train and g3_ood and g3_off)

    diag = summary["diagnostics"]
    brf_dv_b = float(diag["check1c_mondrian_brf30_gz03_critic_dv"]["brf_30_to_40"]["models"]["arm_b_u400"]["dV_net"]["mean"])
    pre20_01_b = float(diag["check1_critic_dv_offside"]["models"]["arm_b_u400"]["farm_00_to_01"]["dV_net"]["mean"])
    st_b = summary["training"]["arm_b_search"]["search_telemetry"]
    live_v = summary.get("verify_66map_arm_b_u400") or summary.get("verify_66map_winner") or {}
    live_target = str(live_v.get("target", ""))
    live_pass = bool(live_v.get("all_passed", False))

    g4_critic = (brf_dv_b > 0.0 and pre20_01_b <= 0.0)
    g4_search = (
        int(st_b.get("count", 0)) > 0
        and float(st_b.get("q_spread_mean_avg", 0.0)) > 0.02
        and float(st_b.get("kl_after_avg", 99.0)) < float(st_b.get("kl_before_avg", 0.0))
        and int(st_b.get("nan_lines", 1)) == 0
    )
    gate4_pre_live = bool(g4_critic and g4_search)
    gate4_pass = bool(gate4_pre_live and live_pass)

    # Decide honest promotion verdict
    a_vs_c13_mm = h2h["A_u422_vs_c13_mm24"]
    a_vs_c13_off = h2h["A_u422_vs_c13_off"]
    off_a = summary["offside_eval"]["arm_a_u422"]
    a_core_ok = (
        float(mm_a["train_r14_mean_wr"]) >= 96.5
        and float(mm_a["train_r14_worst_wr"]) >= 88.0
        and float(mm_a["ood25_mean_wr"]) >= 92.5
        and float(off_a["dfa_ref_wr"]) >= 97.0
        and float(off_a["r13_punisher_wr"]) >= 96.0
        and float(off_a["m4_mean_wr"]) >= 88.0
        and float(off_a["m4_worst_wr"]) >= 75.0
        and bool(off_a["m5_all_3_pass"])
    )
    a_beats_c13 = (
        0.5 * (float(a_vs_c13_mm["wr_pct"]) + float(a_vs_c13_off["wr_pct"])) >= 51.0
        and float(a_vs_c13_mm["wr_pct"]) >= 49.0
        and float(a_vs_c13_off["wr_pct"]) >= 49.0
    )

    if gate1_pass and gate2_pass and gate3_pass and gate4_pre_live:
        tentative_winner = "arm_b_u400"
        verdict = "PROMOTE Arm B" if (live_pass or not live_v) else "KEEP Pure-RL Arm A"
    elif a_core_ok and a_beats_c13 and float(pool_a["offside_max_wr"]) <= 68.0 and float(aud_a["mm24_worst_wr"]) <= 68.0:
        tentative_winner = "arm_a_u422"
        verdict = "KEEP Pure-RL Arm A"
    else:
        # Compare Arm A vs main_c13 transparently even if Arm A doesn't beat every single bar
        tentative_winner = "arm_a_u422" if (a_core_ok and float(a_vs_c13_mm["wr_pct"]) >= 50.0) else "main_c13"
        verdict = "KEEP Pure-RL Arm A" if tentative_winner == "arm_a_u422" else "KEEP main_c13"

    return {
        "gate1_direct_h2h": {
            "passed": gate1_pass,
            "primary_mm24_win": g1_primary,
            "alt_pooled_win": g1_alt,
            "floors_ok": g1_floors,
            "b_vs_a422_mm24_wr": float(b_vs_a422_mm["wr_pct"]),
            "b_vs_a422_mm24_ci95": ci_mm,
            "b_vs_a422_off_wr": float(b_vs_a422_off["wr_pct"]),
            "b_vs_a422_ood25_wr": float(b_vs_a422_ood["wr_pct"]),
            "pooled_24m_off_wr": round(pooled_24_off, 3),
            "b_vs_a400_mm24_wr": float(b_vs_a400_mm["wr_pct"]),
        },
        "gate2_exploitability": {
            "passed": gate2_pass,
            "known_16opp_ok": g2_known,
            "fresh_2seed_mm24_ok": g2_fresh_mm,
            "fresh_2seed_off_ok": g2_fresh_off,
            "arm_b_known_off_max": float(pool_b["offside_max_wr"]),
            "arm_a_known_off_max": float(pool_a["offside_max_wr"]),
            "arm_b_fresh_mm24_worst": float(aud_b["mm24_worst_wr"]),
            "arm_b_fresh_mm24_mean": float(aud_b["mm24_mean_wr"]),
            "arm_a_fresh_mm24_mean": float(aud_a["mm24_mean_wr"]),
            "arm_b_fresh_off_mean": float(aud_b["offside_mean_wr"]),
            "arm_a_fresh_off_mean": float(aud_a["offside_mean_wr"]),
        },
        "gate3_core_benchmarks": {
            "passed": gate3_pass,
            "train_r14_ok": g3_train,
            "ood25_ok": g3_ood,
            "offside_full_ok": g3_off,
            "arm_b_train_r14": float(mm_b["train_r14_mean_wr"]),
            "arm_b_train_r14_worst": float(mm_b["train_r14_worst_wr"]),
            "arm_b_ood25": float(mm_b["ood25_mean_wr"]),
            "arm_a_ood25": float(mm_a["ood25_mean_wr"]),
            "arm_b_dfa_ref": float(off_b["dfa_ref_wr"]),
            "arm_b_r13_punisher": float(off_b["r13_punisher_wr"]),
            "arm_b_m4_mean": float(off_b["m4_mean_wr"]),
            "arm_b_m4_worst": float(off_b["m4_worst_wr"]),
            "arm_b_m5_passed": int(off_b["m5_passed_count"]),
        },
        "gate4_critic_search_live": {
            "passed": gate4_pass,
            "passed_pre_live": gate4_pre_live,
            "critic_ok": g4_critic,
            "search_ok": g4_search,
            "live_66map_ok": live_pass,
            "live_target": live_target,
            "arm_b_mondrian_brf_dv": brf_dv_b,
            "arm_b_pre20_00_to_01_dv": pre20_01_b,
            "arm_b_q_spread_mean": float(st_b.get("q_spread_mean_avg", 0.0)),
            "arm_b_kl_before_avg": float(st_b.get("kl_before_avg", 0.0)),
            "arm_b_kl_after_avg": float(st_b.get("kl_after_avg", 0.0)),
            "arm_b_nan_lines": int(st_b.get("nan_lines", -1)),
        },
        "tentative_winner": tentative_winner,
        "verdict": verdict,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Phase-2 Counterfactual Search 2-Arm Matched-Compute A/B Orchestrator.")
    ap.add_argument("--ckpt-root", type=str, default="checkpoints_phase2_ab")
    ap.add_argument("--log-root", type=str, default="logs/phase2_search_ab")
    ap.add_argument("--data-dir", type=str, default="data")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--diag-worker-json", type=str, default="")
    ap.add_argument("--skip-prune", action="store_true")
    args = ap.parse_args(argv)

    if args.diag_worker_json:
        return run_diag_worker(Path(args.diag_worker_json))

    ckpt_root = REPO_ROOT / args.ckpt_root
    log_root = REPO_ROOT / args.log_root
    ckpt_root.mkdir(parents=True, exist_ok=True)
    log_root.mkdir(parents=True, exist_ok=True)
    campaign_log = log_root / "campaign.log"

    init_ckpt = REPO_ROOT / INIT_CKPT_REL
    src_pool_dir = REPO_ROOT / SOURCE_POOL_REL
    state_path = REPO_ROOT / STATE_JSON_REL
    fork_stages_path = REPO_ROOT / FORK_STAGES_REL
    for req_p in (init_ckpt, state_path, fork_stages_path):
        if not req_p.is_file():
            raise FileNotFoundError(f"Required input missing: {req_p}")

    slot_paths, unique_paths, leak_audit = validate_training_pool(maps_dir=str(Path(args.data_dir) / "maps"))
    offside_map = resolve_map_paths(["offside"], maps_dir=str(Path(args.data_dir) / "maps"))
    ood25_paths = resolve_map_paths(OOD25, maps_dir=str(Path(args.data_dir) / "maps"))

    frozen_pool_dir = ckpt_root / "frozen_pool_c13"
    prior_payoff_path = log_root / "prior_payoff_c13.json"
    state, frozen_names = freeze_shared_inputs(
        frozen_pool_dir=frozen_pool_dir,
        prior_payoff_path=prior_payoff_path,
        state_path=state_path,
        src_pool_dir=src_pool_dir,
        campaign_log=campaign_log,
    )

    arm_a_dir = ckpt_root / "arm_a_pure_rl"
    arm_b_dir = ckpt_root / "arm_b_search"
    arm_a_log = log_root / "arm_a_train.log"
    arm_b_log = log_root / "arm_b_train.log"

    common_flags = build_common_arm_flags(
        slot_paths=slot_paths,
        init_ckpt=init_ckpt,
        frozen_pool_dir=frozen_pool_dir,
        prior_payoff_path=prior_payoff_path,
        fork_stages_path=fork_stages_path,
        data_dir=args.data_dir,
    )
    cmd_arm_a = [
        *common_flags,
        "--save-dir", str(arm_a_dir),
        "--run-name", "phase2_ab_arm_a_pure_rl",
        "--updates", "422",
        "--save-every", "200",
        "--search-every", "0",
        "--log-file", str(arm_a_log),
    ]
    cmd_arm_b = [
        *common_flags,
        "--save-dir", str(arm_b_dir),
        "--run-name", "phase2_ab_arm_b_search",
        "--updates", "400",
        "--save-every", "200",
        "--search-every", "15",
        "--search-roots", "16",
        "--search-k", "8",
        "--search-r", "8",
        "--search-h", "96",
        "--search-distill-steps", "2",
        "--force-macro-probe",
        "--log-file", str(arm_b_log),
    ]

    if args.dry_run:
        print(json.dumps({
            "dry_run": "PASS",
            "frozen_pool_count": len(frozen_names),
            "frozen_pool_names": frozen_names,
            "train_slots": leak_audit["total_slots"],
            "unique_train_maps": leak_audit["unique_maps"],
            "ood25_leakage": len(leak_audit["offending_slugs"]),
            "ood25_eval_maps": len(ood25_paths),
            "arm_a_cmd_len": len(cmd_arm_a),
            "arm_b_cmd_len": len(cmd_arm_b),
            "seed": SEED_AB,
        }, indent=2))
        return 0

    # =========================================================================
    # Stage 1: Sequential Training (Arm B first to verify [SEARCH U15] fast, then Arm A)
    # =========================================================================
    train_meta_path = log_root / "train_meta.json"
    train_meta: Dict[str, Any] = (
        json.loads(train_meta_path.read_text(encoding="utf-8")) if train_meta_path.is_file() else {}
    )

    arm_b_u400 = arm_b_dir / "latest.pt"
    if not arm_b_u400.is_file():
        _log("=== STAGE 1A: Training Arm B (Counterfactual Search + Soft-KL Distill, 400u) ===", campaign_log)
        t_b = _run_cmd(cmd_arm_b, label="train:arm_b_search")
        train_meta["arm_b_search"] = {
            "updates": 400,
            "wall_s": t_b,
            "completed_utc": _utc_now(),
            "ckpt_u200": str(arm_b_dir / "ckpt_u200.pt"),
            "ckpt_u400": str(arm_b_dir / "ckpt_u400.pt"),
            "latest": str(arm_b_u400),
            "log_file": str(arm_b_log),
        }
        _write_json_atomic(train_meta_path, train_meta)
    search_telem = parse_search_telemetry(arm_b_log)
    train_meta.setdefault("arm_b_search", {})["search_telemetry"] = search_telem
    train_meta["arm_b_search"]["nan_lines"] = count_nan_lines(arm_b_log)
    _write_json_atomic(train_meta_path, train_meta)
    _log(
        f"Arm B done: wall={train_meta['arm_b_search'].get('wall_s')}s | search_rounds={search_telem['count']} "
        f"| Q_spread={search_telem.get('q_spread_mean_avg')} | KL={search_telem.get('kl_before_avg')}->{search_telem.get('kl_after_avg')} "
        f"| NaNs={train_meta['arm_b_search']['nan_lines']}",
        campaign_log,
    )
    if search_telem["count"] == 0:
        raise RuntimeError(f"Arm B completed with 0 [SEARCH U...] rounds! Check {arm_b_log}")

    arm_a_u422 = arm_a_dir / "latest.pt"
    arm_a_u400 = arm_a_dir / "ckpt_u400.pt"
    if not arm_a_u422.is_file():
        _log("=== STAGE 1B: Training Arm A (Pure-RL Control, 422u matched compute + u400) ===", campaign_log)
        t_a = _run_cmd(cmd_arm_a, label="train:arm_a_pure_rl")
        train_meta["arm_a_pure_rl"] = {
            "updates": 422,
            "wall_s": t_a,
            "completed_utc": _utc_now(),
            "ckpt_u200": str(arm_a_dir / "ckpt_u200.pt"),
            "ckpt_u400": str(arm_a_u400),
            "latest": str(arm_a_u422),
            "log_file": str(arm_a_log),
        }
        _write_json_atomic(train_meta_path, train_meta)
    train_meta.setdefault("arm_a_pure_rl", {})["nan_lines"] = count_nan_lines(arm_a_log)
    _write_json_atomic(train_meta_path, train_meta)
    _log(
        f"Arm A done: wall={train_meta['arm_a_pure_rl'].get('wall_s')}s | NaNs={train_meta['arm_a_pure_rl']['nan_lines']}",
        campaign_log,
    )

    for req_ck in (arm_a_u400, arm_a_u422, arm_b_u400):
        if not req_ck.is_file():
            raise FileNotFoundError(f"Expected trained checkpoint missing: {req_ck}")

    # =========================================================================
    # Stage 2a: Direct Paired Mirrored H2H (`max_ticks=28000`)
    # =========================================================================
    direct_h2h_path = log_root / "direct_h2h.json"
    if direct_h2h_path.is_file():
        direct_h2h = json.loads(direct_h2h_path.read_text(encoding="utf-8"))
    else:
        _log("=== STAGE 2A: Direct Paired Mirrored H2H (B vs A422, B vs A400, Both vs C13) ===", campaign_log)
        direct_pairs = [
            {"label": "B_u400_vs_A_u422_mm24", "ckpt_a": str(arm_b_u400), "ckpt_b": str(arm_a_u422), "map_paths": list(unique_paths), "n_games": 384, "batch_size": 192, "seed": SEED_AB + 101},
            {"label": "B_u400_vs_A_u422_off", "ckpt_a": str(arm_b_u400), "ckpt_b": str(arm_a_u422), "map_paths": list(offside_map), "n_games": 400, "batch_size": 200, "seed": SEED_AB + 102},
            {"label": "B_u400_vs_A_u422_ood25", "ckpt_a": str(arm_b_u400), "ckpt_b": str(arm_a_u422), "map_paths": list(ood25_paths), "n_games": 200, "batch_size": 100, "seed": SEED_AB + 103},
            {"label": "B_u400_vs_A_u400_mm24", "ckpt_a": str(arm_b_u400), "ckpt_b": str(arm_a_u400), "map_paths": list(unique_paths), "n_games": 384, "batch_size": 192, "seed": SEED_AB + 104},
            {"label": "B_u400_vs_A_u400_off", "ckpt_a": str(arm_b_u400), "ckpt_b": str(arm_a_u400), "map_paths": list(offside_map), "n_games": 400, "batch_size": 200, "seed": SEED_AB + 105},
            {"label": "B_u400_vs_A_u400_ood25", "ckpt_a": str(arm_b_u400), "ckpt_b": str(arm_a_u400), "map_paths": list(ood25_paths), "n_games": 200, "batch_size": 100, "seed": SEED_AB + 106},
            {"label": "B_u400_vs_c13_mm24", "ckpt_a": str(arm_b_u400), "ckpt_b": str(init_ckpt), "map_paths": list(unique_paths), "n_games": 240, "batch_size": 120, "seed": SEED_AB + 107},
            {"label": "B_u400_vs_c13_off", "ckpt_a": str(arm_b_u400), "ckpt_b": str(init_ckpt), "map_paths": list(offside_map), "n_games": 100, "batch_size": 100, "seed": SEED_AB + 108},
            {"label": "A_u422_vs_c13_mm24", "ckpt_a": str(arm_a_u422), "ckpt_b": str(init_ckpt), "map_paths": list(unique_paths), "n_games": 240, "batch_size": 120, "seed": SEED_AB + 109},
            {"label": "A_u422_vs_c13_off", "ckpt_a": str(arm_a_u422), "ckpt_b": str(init_ckpt), "map_paths": list(offside_map), "n_games": 100, "batch_size": 100, "seed": SEED_AB + 110},
        ]
        direct_h2h = run_h2h_pairs_chunked(
            direct_pairs, work_dir=log_root / "h2h", tag="direct_ab", data_dir=args.data_dir, log_file=campaign_log
        )
        _write_json_atomic(direct_h2h_path, direct_h2h)
    _log(
        f"Direct H2H: B vs A422 mm24={direct_h2h['B_u400_vs_A_u422_mm24']['wr_pct']:.2f}% "
        f"off={direct_h2h['B_u400_vs_A_u422_off']['wr_pct']:.2f}% "
        f"ood25={direct_h2h['B_u400_vs_A_u422_ood25']['wr_pct']:.2f}% | "
        f"B vs A400 mm24={direct_h2h['B_u400_vs_A_u400_mm24']['wr_pct']:.2f}%",
        campaign_log,
    )

    # =========================================================================
    # Stage 2b: TRAIN_R14 + OOD25 (`--ood-games 50`, `--max-ticks 28000`)
    # =========================================================================
    multimap_eval: Dict[str, Any] = {}
    for arm_key, arm_ckpt, s_off in (("arm_a_u422", arm_a_u422, 201), ("arm_b_u400", arm_b_u400, 202)):
        out_j = log_root / f"eval_multimap_{arm_key}.json"
        if not out_j.is_file():
            _log(f"=== STAGE 2B: TRAIN_R14 + OOD25 ({arm_key}) ===", campaign_log)
            _run_cmd(
                [
                    PY_EXE, str(REPO_ROOT / "scripts" / "eval_r14_multimap_suite.py"),
                    "--ckpts", f"{arm_key}={arm_ckpt}",
                    "--suites", "train_r14,ood25",
                    "--ood-games", "50",
                    "--batch-size", "128",
                    "--max-ticks", "28000",
                    "--data-dir", args.data_dir,
                    "--seed", str(SEED_AB + s_off),
                    "--out-json", str(out_j),
                    "--out-md", str(log_root / f"eval_multimap_{arm_key}.md"),
                ],
                log_path=log_root / f"eval_multimap_{arm_key}.log",
                label=f"multimap:{arm_key}",
            )
        multimap_eval[arm_key] = summarize_multimap_eval(json.loads(out_j.read_text(encoding="utf-8")))
        _log(
            f"MultiMap {arm_key}: TRAIN_R14={multimap_eval[arm_key]['train_r14_mean_wr']:.2f}% "
            f"(worst {multimap_eval[arm_key]['train_r14_worst_map']} {multimap_eval[arm_key]['train_r14_worst_wr']:.1f}%) | "
            f"OOD25={multimap_eval[arm_key]['ood25_mean_wr']:.2f}% "
            f"(worst {multimap_eval[arm_key]['ood25_worst_map']} {multimap_eval[arm_key]['ood25_worst_wr']:.1f}%)",
            campaign_log,
        )

    # =========================================================================
    # Stage 2c: Offside Full (`--tier full`, `--max-ticks 28000`, 9,800g)
    # =========================================================================
    offside_eval: Dict[str, Any] = {}
    for arm_key, arm_ckpt, s_off in (("arm_a_u422", arm_a_u422, 301), ("arm_b_u400", arm_b_u400, 302)):
        out_j = log_root / f"eval_offside_full_{arm_key}.json"
        if not out_j.is_file():
            _log(f"=== STAGE 2C: Offside Full 9,800g ({arm_key}) ===", campaign_log)
            _run_cmd(
                [
                    PY_EXE, str(REPO_ROOT / "scripts" / "eval_offside_farm_suite.py"),
                    "--ckpt", str(arm_ckpt),
                    "--tier", "full",
                    "--max-ticks", "28000",
                    "--data-dir", args.data_dir,
                    "--seed", str(SEED_AB + s_off),
                    "--out-json", str(out_j),
                    "--out-md", str(log_root / f"eval_offside_full_{arm_key}.md"),
                ],
                log_path=log_root / f"eval_offside_full_{arm_key}.log",
                label=f"offside_full:{arm_key}",
            )
        offside_eval[arm_key] = _extract_offside_details(json.loads(out_j.read_text(encoding="utf-8")))
        oe = offside_eval[arm_key]
        _log(
            f"Offside Full {arm_key}: DfaRef={oe['dfa_ref_wr']:.2f}% R13P={oe['r13_punisher_wr']:.2f}% "
            f"M4={oe['m4_mean_wr']:.2f}% (worst {oe['m4_worst_member']} {oe['m4_worst_wr']:.1f}%) M5={oe['m5_passed_count']}/3",
            campaign_log,
        )

    # =========================================================================
    # Stage 2d: Frozen 16-Opp Pool H2H (100g Offside all 16 + 120g 24-map promoted/top-6)
    # =========================================================================
    frozen_pool_h2h_path = log_root / "frozen_pool_h2h.json"
    if frozen_pool_h2h_path.is_file():
        frozen_pool_h2h = json.loads(frozen_pool_h2h_path.read_text(encoding="utf-8"))
    else:
        _log("=== STAGE 2D: Frozen 16-Opp Pool H2H (Both Arms) ===", campaign_log)
        promoted_names = [str(e["name"]) for e in state.get("promoted_exploiters", [])]
        frozen_pool_h2h = {}
        for arm_idx, (arm_key, arm_ckpt) in enumerate((("arm_a_u422", arm_a_u422), ("arm_b_u400", arm_b_u400))):
            off_pairs = [
                {
                    "label": nm,
                    "ckpt_a": str(frozen_pool_dir / f"{nm}.pt"),
                    "ckpt_b": str(arm_ckpt),
                    "map_paths": list(offside_map),
                    "n_games": 100,
                    "batch_size": 100,
                    "seed": SEED_AB + 400 + arm_idx * 100 + i,
                }
                for i, nm in enumerate(frozen_names)
            ]
            off_res = run_h2h_pairs_chunked(
                off_pairs, work_dir=log_root / "h2h", tag=f"pool_off_{arm_key}", data_dir=args.data_dir, log_file=campaign_log
            )
            off_wrs = {nm: round(float(r["wr_pct"]), 2) for nm, r in off_res.items()}
            top6 = [nm for nm, _ in sorted(off_wrs.items(), key=lambda kv: kv[1], reverse=True)[:6]]
            mm_targets = [nm for nm in dict.fromkeys(top6 + promoted_names) if nm in frozen_names]
            mm_pairs = [
                {
                    "label": nm,
                    "ckpt_a": str(frozen_pool_dir / f"{nm}.pt"),
                    "ckpt_b": str(arm_ckpt),
                    "map_paths": list(unique_paths),
                    "n_games": 120,
                    "batch_size": 120,
                    "seed": SEED_AB + 600 + arm_idx * 100 + i,
                }
                for i, nm in enumerate(mm_targets)
            ]
            mm_res = run_h2h_pairs_chunked(
                mm_pairs, work_dir=log_root / "h2h", tag=f"pool_mm_{arm_key}", data_dir=args.data_dir, log_file=campaign_log
            )
            worst_off_nm = max(off_wrs, key=lambda k: off_wrs[k])
            mm_wrs = {nm: round(float(r["wr_pct"]), 2) for nm, r in mm_res.items()}
            worst_mm_nm = max(mm_wrs, key=lambda k: mm_wrs[k]) if mm_wrs else ""
            frozen_pool_h2h[arm_key] = {
                "offside_max_wr": float(off_wrs[worst_off_nm]),
                "offside_worst_opp": worst_off_nm,
                "offside_mean_wr": round(sum(off_wrs.values()) / len(off_wrs), 2),
                "offside_h2h": off_res,
                "mm24_max_wr": float(mm_wrs[worst_mm_nm]) if worst_mm_nm else 0.0,
                "mm24_worst_opp": worst_mm_nm,
                "mm24_targets": mm_targets,
                "mm24_h2h": mm_res,
            }
            _log(
                f"Frozen Pool {arm_key}: Offside max={off_wrs[worst_off_nm]:.2f}% ({worst_off_nm}), "
                f"mean={frozen_pool_h2h[arm_key]['offside_mean_wr']:.2f}% | "
                f"MM24 max={frozen_pool_h2h[arm_key]['mm24_max_wr']:.2f}% ({worst_mm_nm})",
                campaign_log,
            )
        _write_json_atomic(frozen_pool_h2h_path, frozen_pool_h2h)

    # =========================================================================
    # Stage 2e: Critic & BRF/GZ Diagnostics + 160g Long-4 Cash-Ready Fork Rollout
    # =========================================================================
    diag_path = log_root / "diagnostics.json"
    if not diag_path.is_file():
        _log("=== STAGE 2E: Critic & BRF/GZ Diagnostics + 160g Long-4 Fork Rollout ===", campaign_log)
        diag_job = log_root / "diag_job.json"
        _write_json_atomic(diag_job, {
            "data_dir": args.data_dir,
            "long4_archive": LONG4_ARCHIVE_REL,
            "out_json": str(diag_path),
            "checkpoints": {
                "main_c13": str(init_ckpt),
                "arm_a_u422": str(arm_a_u422),
                "arm_b_u400": str(arm_b_u400),
            },
        })
        _run_cmd(
            [PY_EXE, str(Path(__file__).resolve()), "--diag-worker-json", str(diag_job)],
            log_path=log_root / "diagnostics.log",
            label="diagnostics:critic_brf_long4",
        )
    diagnostics = json.loads(diag_path.read_text(encoding="utf-8"))

    # =========================================================================
    # Stage 2f: Fresh s2_cross & s3_rush Best-Iterate Exploitability Audit (4 x 250u)
    # =========================================================================
    audit_path = log_root / "exploitability_audit.json"
    if audit_path.is_file():
        exploitability_audit = json.loads(audit_path.read_text(encoding="utf-8"))
    else:
        _log("=== STAGE 2F: Fresh s2_cross & s3_rush Exploitability Audit (4 x 250u) ===", campaign_log)
        exploitability_audit = {}
        for arm_idx, (arm_key, arm_ckpt) in enumerate((("arm_a_u422", arm_a_u422), ("arm_b_u400", arm_b_u400))):
            target_dir = ckpt_root / f"audit_target_{arm_key}"
            target_dir.mkdir(parents=True, exist_ok=True)
            _link_or_copy(arm_ckpt, target_dir / f"{arm_key}.pt")

            eval_mm_jobs: List[Dict[str, Any]] = []
            iter_paths: Dict[str, Path] = {}
            train_times: Dict[str, float] = {}
            for s_i, (s_nm, s_init_rel) in enumerate(AUDIT_SEEDS):
                s_init = REPO_ROOT / s_init_rel
                if not s_init.is_file():
                    raise FileNotFoundError(f"Audit seed init missing: {s_init}")
                s_dir = ckpt_root / f"audit_{arm_key}_{s_nm}"
                s_log = log_root / f"audit_{arm_key}_{s_nm}.log"
                if not (s_dir / "latest.pt").is_file():
                    cmd_s = [
                        PY_EXE, "-m", "rl.train_v5",
                        "--data-dir", args.data_dir,
                        "--map-paths", *list(slot_paths),
                        "--save-dir", str(s_dir),
                        "--run-name", f"p2ab_audit_{arm_key}_{s_nm}",
                        "--init-ckpt", str(s_init),
                        "--league-dir", str(target_dir),
                        "--league-frac", "1.0",
                        "--pfsp-mode", "uniform",
                        "--pfsp-k-sim", "1",
                        "--mode", "28",
                        "--updates", "250",
                        "--save-every", "100",
                        "--seed", str(SEED_AB + 1000 + arm_idx * 100 + s_i),
                        *BASE_PPO_FLAGS,
                        *EXPLOITER_PPO_FLAGS,
                        "--log-file", str(s_log),
                    ]
                    dt_s = _run_cmd(cmd_s, label=f"audit:{arm_key}:{s_nm}")
                    train_times[s_nm] = dt_s
                    _log(f"Audit {arm_key} {s_nm} trained ({dt_s:.1f}s)", campaign_log)
                for u in AUDIT_ITERATES:
                    it_p = (s_dir / "latest.pt") if u == 250 else (s_dir / f"ckpt_u{u}.pt")
                    if it_p.is_file():
                        lbl = f"{s_nm}:u{u}"
                        iter_paths[lbl] = it_p
                        eval_mm_jobs.append({
                            "label": lbl,
                            "ckpt_a": str(it_p),
                            "ckpt_b": str(arm_ckpt),
                            "map_paths": list(unique_paths),
                            "n_games": 200,
                            "batch_size": 100,
                            "seed": SEED_AB + 2000 + arm_idx * 100 + s_i * 10 + (u // 50),
                        })

            mm_h2h = run_h2h_pairs_chunked(
                eval_mm_jobs, work_dir=log_root / "h2h", tag=f"audit_mm_{arm_key}", data_dir=args.data_dir, log_file=campaign_log
            )
            per_seed: Dict[str, Dict[str, Any]] = {}
            off_jobs: List[Dict[str, Any]] = []
            for s_i, (s_nm, _) in enumerate(AUDIT_SEEDS):
                it_map = {f"u{u}": mm_h2h[f"{s_nm}:u{u}"] for u in AUDIT_ITERATES if f"{s_nm}:u{u}" in mm_h2h}
                best_it = max(it_map, key=lambda k: float(it_map[k]["wr_pct"]))
                per_seed[s_nm] = {
                    "iterates_mm24": it_map,
                    "best_iterate": best_it,
                    "best_mm24_wr": round(float(it_map[best_it]["wr_pct"]), 2),
                    "best_mm24_wdl": str(it_map[best_it]["wdl"]),
                    "best_mm24_ci95": it_map[best_it].get("paired_ci95_pct"),
                    "best_mm24_skew_pp": float(it_map[best_it].get("seat_skew_pp", 0.0)),
                    "best_mm24_avg_round": float(it_map[best_it].get("avg_round", 0.0)),
                    "train_wall_s": train_times.get(s_nm, 0.0),
                }
                off_jobs.append({
                    "label": s_nm,
                    "ckpt_a": str(iter_paths[f"{s_nm}:{best_it}"]),
                    "ckpt_b": str(arm_ckpt),
                    "map_paths": list(offside_map),
                    "n_games": 100,
                    "batch_size": 100,
                    "seed": SEED_AB + 2500 + arm_idx * 100 + s_i,
                })
            off_h2h = run_h2h_pairs_chunked(
                off_jobs, work_dir=log_root / "h2h", tag=f"audit_off_{arm_key}", data_dir=args.data_dir, log_file=campaign_log
            )
            for s_nm, r_o in off_h2h.items():
                per_seed[s_nm]["best_offside"] = r_o
                per_seed[s_nm]["best_offside_wr"] = round(float(r_o["wr_pct"]), 2)

            mm_bests = [per_seed[s]["best_mm24_wr"] for s, _ in AUDIT_SEEDS]
            off_bests = [per_seed[s]["best_offside_wr"] for s, _ in AUDIT_SEEDS]
            exploitability_audit[arm_key] = {
                "seeds": per_seed,
                "mm24_worst_wr": round(max(mm_bests), 2),
                "mm24_mean_wr": round(sum(mm_bests) / len(mm_bests), 2),
                "offside_worst_wr": round(max(off_bests), 2),
                "offside_mean_wr": round(sum(off_bests) / len(off_bests), 2),
            }
            _log(
                f"Audit {arm_key}: 24m worst={exploitability_audit[arm_key]['mm24_worst_wr']:.2f}% "
                f"mean={exploitability_audit[arm_key]['mm24_mean_wr']:.2f}% | "
                f"Off worst={exploitability_audit[arm_key]['offside_worst_wr']:.2f}% "
                f"mean={exploitability_audit[arm_key]['offside_mean_wr']:.2f}%",
                campaign_log,
            )
        _write_json_atomic(audit_path, exploitability_audit)

    # Assemble preliminary summary before 66-map verify to pick winning arm
    summary: Dict[str, Any] = {
        "schema": "v5_phase2_counterfactual_search_ab_v1",
        "timestamp_utc": _utc_now(),
        "seed": SEED_AB,
        "init_ckpt": INIT_CKPT_REL,
        "frozen_pool_count": len(frozen_names),
        "frozen_pool_names": frozen_names,
        "training": train_meta,
        "direct_h2h": direct_h2h,
        "multimap_eval": multimap_eval,
        "offside_eval": offside_eval,
        "frozen_pool_h2h": frozen_pool_h2h,
        "diagnostics": diagnostics,
        "exploitability_audit": exploitability_audit,
        "verify_66map_winner": {},
    }
    pre_gates = evaluate_4_gates(summary)
    winner_key = pre_gates["tentative_winner"]
    winner_ckpt_map = {
        "arm_b_u400": arm_b_u400,
        "arm_a_u422": arm_a_u422,
        "main_c13": init_ckpt,
    }
    winner_ckpt = winner_ckpt_map[winner_key]

    # =========================================================================
    # Stage 2g: 66-Map btdb_live CPU Release Verification on Winning Arm
    # =========================================================================
    verify_json_path = log_root / f"verify_66map_{winner_key}.json"
    if not verify_json_path.is_file():
        _log(f"=== STAGE 2G: 66-Map btdb_live CPU Verification on Winner ({winner_key}: {winner_ckpt}) ===", campaign_log)
        _run_cmd(
            [
                PY_EXE, str(REPO_ROOT / "scripts" / "verify_btdb_live_release.py"),
                "--v5-ckpt", str(winner_ckpt),
                "--ticks-per-map", "10",
                "--out-json", str(verify_json_path),
            ],
            log_path=log_root / f"verify_66map_{winner_key}.log",
            label=f"verify_66map:{winner_key}",
        )
    def _pack_verify(v_key: str, v_ckpt: Path, v_path: Path) -> Dict[str, Any]:
        vd = json.loads(v_path.read_text(encoding="utf-8"))
        g2 = vd.get("gate2_agent_66map_bench", {})
        g4 = vd.get("gate4_offline_dry_run", {})
        g5 = vd.get("gate5_rust_btdb_env_parity", {})
        return {
            "winner_key": v_key,
            "target": str(v_ckpt),
            "json_path": str(v_path),
            "all_passed": bool(vd.get("all_passed", False)),
            "wall_s": float(vd.get("wall_s", 0.0)),
            "g1_oracle_66": vd.get("gate1_cold_oracle_summary", {}).get("passed", False),
            "g2_bench_66": {
                "passed": g2.get("passed", False),
                "p50_ms": g2.get("tick_latency_ms", {}).get("p50_ms", 0.0),
                "p99_ms": g2.get("tick_latency_ms", {}).get("p99_ms", 0.0),
                "max_ms": g2.get("tick_latency_ms", {}).get("max_ms", 0.0),
                "set_map_p50_ms": g2.get("set_map_ms", {}).get("p50_ms", 0.0),
                "rss_mb": g2.get("rss_peak_mb", g2.get("rss_mb", 0.0)),
            },
            "g3_decode_52": vd.get("gate3_52action_decode", {}).get("passed", False),
            "g4_offline_dry": {
                "passed": g4.get("passed", False),
                "action": g4.get("action", ""),
                "value_est": g4.get("value_est", 0.0),
            },
            "g5_rust_parity": {
                "passed": g5.get("passed", False),
                "max_abs_diff": g5.get("max_abs_diff", 1.0),
                "argmax_match_pct": g5.get("argmax_match_pct", 0.0),
            },
        }

    summary["verify_66map_winner"] = _pack_verify(winner_key, winner_ckpt, verify_json_path)
    verify_b_path = log_root / "verify_66map_arm_b_u400.json"
    if verify_b_path.is_file():
        summary["verify_66map_arm_b_u400"] = _pack_verify("arm_b_u400", arm_b_u400, verify_b_path)
    summary["promotion_gates"] = evaluate_4_gates(summary)

    # =========================================================================
    # Stage 2h: Disk Hygiene — Prune Intermediate ckpt_u100/u200 inside audit_*
    # =========================================================================
    pruned_files, pruned_bytes = 0, 0
    if not args.skip_prune:
        for ad in sorted(ckpt_root.glob("audit_*")):
            if ad.name.startswith("audit_target_"):
                for f in ad.rglob("*"):
                    if f.is_file():
                        pruned_files += 1
                        pruned_bytes += f.stat().st_size
                shutil.rmtree(ad, ignore_errors=True)
            elif ad.is_dir():
                for pat in ("ckpt_u100.pt", "ckpt_u200.pt"):
                    for f in ad.glob(pat):
                        pruned_files += 1
                        pruned_bytes += f.stat().st_size
                        f.unlink()
    summary["disk_hygiene"] = {
        "pruned_files": pruned_files,
        "pruned_gb": round(pruned_bytes / (1024 ** 3), 3),
        "preserved_checkpoints": [
            str(arm_a_u400),
            str(arm_a_u422),
            str(arm_b_u400),
        ],
    }

    summary_path = log_root / "summary.json"
    _write_json_atomic(summary_path, summary)
    pg = summary["promotion_gates"]
    _log(
        f"=== PHASE-2 SEARCH A/B COMPLETE === Verdict: {pg['verdict']} | "
        f"G1={pg['gate1_direct_h2h']['passed']} G2={pg['gate2_exploitability']['passed']} "
        f"G3={pg['gate3_core_benchmarks']['passed']} G4={pg['gate4_critic_search_live']['passed']} | "
        f"Pruned {pruned_files} files ({summary['disk_hygiene']['pruned_gb']:.2f} GB)",
        campaign_log,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
