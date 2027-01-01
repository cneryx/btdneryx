"""
Phase-2 Search v4 Grand-Slam Graduation & 66-Map Release Orchestrator
(`scripts/run_phase2_search_v4_graduation.py`).

Trains `checkpoints_phase2_v4/main_s16_search_v4.pt` (400u, mode=35, seed=216901) initialized
from `checkpoints_phase2_v3/main_s15_search_v3.pt` (WITHOUT `--reset-critic-farm-residuals-init`
so we preserve its record 98%-positive Mondrian BRF critic and 49.1% 4-2 BRF policy) with a
gentle polish LR schedule (`4.5e-5 -> 1.5e-5`, `critic_lr=2.0e-4`, `ent=0.0010 -> 0.00030`)
against a frozen 24-opponent read-only sparring pool (`pool_21` + `main_s15_search_v3_snap` +
`audit_s1_main_s15` + `audit_s3_rush_s15`), pinning `audit_s1_main_s14` at the 0.18 Offside top
cap under the proven Counterfactual Search cadence (`--search-every 15 --search-distill-steps 2`).

Then runs the FULL unrelaxed single-model certification battery (`max_ticks=28000`):
  1. Direct Mirrored H2H vs main_s15_search_v3 (384g 24m, 400g Off, 200g OOD25),
     main_s14_search_v2 (240g 24m, 200g Off), and Arm A u422 (240g 24m, 200g Off)
  2. TRAIN_R14 (1,600g) + OOD25 (2,500g, --ood-games 50)
  3. Offside Full Acceptance Suite (--tier full, 9,800g)
  4. All 24 Pool Opponents H2H (100g Offside all 24 + 120g 24-map top threats)
  5. Critic & BRF/GZ Diagnostics + 160g Long-4 cash-ready fork rollout (max_ticks=42000)
  6. FULL Apples-to-Apples 3-Seed x 400u Fresh Exploitability Audit
     (`s1_main`, `s2_cross`, `s3_rush`, `{u100,u200,u300,u400}` on 200g 24-map AND
     unconditional 100g Offside on all 3 seeds' best iterates) + official `evaluate_single_policy_verdict`
  7. 66-Map `btdb_live` CPU Release Verification (`verify_66map_search_v4.json`)
  8. `v5_deploy_router_v1` `indoor_pools` Rescue Export (`deploy_router_s16_release.json`) +
     66-Map `btdb_live` CPU Verification (`verify_66map_router_s16.json`)
  9. Disk hygiene pruning intermediate audit checkpoints while preserving best iterates.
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

from rl.map_partitions import OOD25, resolve_map_paths
from scripts.eval_verdict_utils import evaluate_single_policy_verdict
from scripts.export_deploy_bundle import (
    ROUTER_SCHEMA,
    _format_portable_path,
    inspect_checkpoint_cpu,
    validate_members_compatibility,
)
from scripts.run_multimap_league import (
    BASE_PPO_FLAGS,
    EXPLOITER_PPO_FLAGS,
    run_h2h_pairs_chunked,
    summarize_multimap_eval,
    validate_training_pool,
    write_prior_payoff_json,
)
from scripts.run_phase2_search_ab import (
    _extract_offside_details,
    count_nan_lines,
    parse_search_telemetry,
)
from scripts.run_phase2_search_v3_graduation import (
    _link_or_copy,
    _normalize_bounded_simplex,
    _pack_verify,
    _run_cmd,
    _utc_now,
    _write_json_atomic,
)

PY_EXE = sys.executable
SEED_V4 = 216901

INIT_CKPT_REL = "checkpoints_phase2_v3/main_s15_search_v3.pt"
MAIN_S14_V2_REL = "checkpoints_phase2_v2/main_s14_search_v2.pt"
ARM_A_U422_REL = "checkpoints_phase2_ab/arm_a_pure_rl/latest.pt"
ARM_B_V1_REL = "checkpoints_phase2_ab/arm_b_search/latest.pt"
MAIN_C13_REL = "checkpoints_multimap_league/main_c13.pt"
MAIN_C11_REL = "checkpoints_multimap_league/main_c11.pt"
POOL_21_REL = "checkpoints_phase2_v3/pool_21"
AUDIT_S1_MAIN_S15_REL = "checkpoints_phase2_v3/audit_s1_main/best_u100.pt"
AUDIT_S3_RUSH_S15_REL = "checkpoints_phase2_v3/audit_s3_rush/best_u400.pt"
FORK_STAGES_REL = "logs/multimap_league/fork_stages_multimap_brf_gz_c10.json"
LONG4_ARCHIVE_REL = "data/fork_archives/multimap_long4_brf_gz_ready_train.btdbarch"
AB_SUMMARY_REL = "logs/phase2_search_ab/summary.json"
V3_SUMMARY_REL = "logs/phase2_search_v3/summary.json"

AUDIT_ITERATES_V4: Tuple[int, ...] = (100, 200, 300, 400)
TOP_MM_THREATS_MANDATORY: Tuple[str, ...] = (
    "audit_s1_main_s14",
    "audit_s1_main_s15",
    "audit_s3_rush_s15",
    "main_s15_search_v3_snap",
    "main_s14_search_v2_snap",
    "arm_b_search_v1",
    "audit_s3_rush_s14",
    "exp_main_c13",
)


def _log(msg: str, log_file: Optional[Path] = None) -> None:
    line = f"[{_utc_now()}][Phase2SearchV4] {msg}"
    print(line, flush=True)
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with open(log_file, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def build_pool_24_and_prior_payoff(
    *,
    pool_24_dir: Path,
    prior_payoff_path: Path,
    pool_21_dir: Path,
    main_s15_v3_path: Path,
    audit_s1_main_s15_path: Path,
    audit_s3_rush_s15_path: Path,
    campaign_log: Path,
) -> Tuple[List[str], Dict[str, float], Dict[str, float]]:
    src_21 = sorted(pool_21_dir.glob("*.pt"))
    if len(src_21) != 21:
        raise RuntimeError(f"Expected 21 pool checkpoints in {pool_21_dir}, found {len(src_21)}")
    for req_p in (main_s15_v3_path, audit_s1_main_s15_path, audit_s3_rush_s15_path):
        if not req_p.is_file():
            raise FileNotFoundError(f"Missing pool_24 opponent checkpoint: {req_p}")

    entries: Dict[str, Path] = {p.stem: p for p in src_21}
    entries["main_s15_search_v3_snap"] = main_s15_v3_path
    entries["audit_s1_main_s15"] = audit_s1_main_s15_path
    entries["audit_s3_rush_s15"] = audit_s3_rush_s15_path
    if len(entries) != 24:
        raise RuntimeError(f"Expected exactly 24 unique pool opponents, got {len(entries)}")

    pool_24_dir.mkdir(parents=True, exist_ok=True)
    wanted = {f"{nm}.pt" for nm in entries}
    for old in pool_24_dir.glob("*.pt"):
        if old.name not in wanted:
            old.unlink()
    for nm, src in sorted(entries.items()):
        _link_or_copy(src, pool_24_dir / f"{nm}.pt")

    pool_names = sorted(entries.keys())

    # Bounded priors within [0.02, 0.18], sum == 1.00000000:
    # weights_off: audit_s1_main_s14 pinned at TOP cap (0.18), permanent 0.08 floor on
    #   audit_s3_rush_s14, audit_s3_rush_c13, offside_s18_rush_defender;
    #   strong anti-forgetting mass on audit_s1_main_s15, audit_s3_rush_s15, main_s15_search_v3_snap.
    weights_off_raw: Dict[str, float] = {nm: 0.02 for nm in pool_names}
    weights_off_raw.update({
        "audit_s1_main_s14": 0.18,
        "audit_s1_main_s15": 0.10,
        "audit_s3_rush_s15": 0.10,
        "main_s15_search_v3_snap": 0.08,
        "audit_s3_rush_s14": 0.08,
        "audit_s3_rush_c13": 0.08,
        "offside_s18_rush_defender": 0.08,
        "exp_farm18_self": 0.04,
        "arm_b_search_v1": 0.04,
        "r17_s3_tempo_jugg": 0.04,
        "audit_s2_cross_c13": 0.04,
    })
    off_floors: Dict[str, float] = {
        "audit_s1_main_s14": 0.18,
        "audit_s3_rush_s14": 0.08,
        "audit_s3_rush_c13": 0.08,
        "offside_s18_rush_defender": 0.08,
    }

    weights_mm_raw: Dict[str, float] = {nm: 0.02 for nm in pool_names}
    weights_mm_raw.update({
        "audit_s1_main_s15": 0.16,
        "audit_s1_main_s14": 0.16,
        "arm_b_search_v1": 0.12,
        "main_s15_search_v3_snap": 0.10,
        "audit_s3_rush_s15": 0.08,
        "exp_main_c13": 0.06,
        "main_s14_search_v2_snap": 0.06,
    })

    w_off = _normalize_bounded_simplex(weights_off_raw, floors=off_floors, cap=0.18, default_floor=0.02)
    w_mm = _normalize_bounded_simplex(weights_mm_raw, floors={}, cap=0.18, default_floor=0.02)
    w_pooled = _normalize_bounded_simplex(
        {nm: 0.5 * (w_off[nm] + w_mm[nm]) for nm in pool_names},
        floors={},
        cap=0.18,
        default_floor=0.02,
    )

    # Seed known attacker WRs from main_s15_search_v3's actual evaluated Offside H2H + fresh audit WRs
    known_attacker_wrs: Dict[str, float] = {nm: 20.0 for nm in pool_names}
    v3_sum_p = REPO_ROOT / V3_SUMMARY_REL
    if v3_sum_p.is_file():
        v3_sum = json.loads(v3_sum_p.read_text(encoding="utf-8"))
        v3_pool_off = (v3_sum.get("pool21_h2h") or {}).get("offside_wrs") or {}
        for nm, wr in v3_pool_off.items():
            if nm in known_attacker_wrs:
                known_attacker_wrs[nm] = float(wr)
    known_attacker_wrs["audit_s1_main_s15"] = 56.5
    known_attacker_wrs["audit_s3_rush_s15"] = 53.0
    known_attacker_wrs["main_s15_search_v3_snap"] = 50.0

    write_prior_payoff_json(
        pool_24_dir,
        w_pooled,
        prior_payoff_path,
        known_attacker_wrs=known_attacker_wrs,
        weights_off=w_off,
        weights_mm=w_mm,
    )
    _log(
        f"Built read-only pool_24 ({len(pool_names)} opps) -> {pool_24_dir} | "
        f"prior_payoff_24 -> {prior_payoff_path} "
        f"(off=[{min(w_off.values()):.4f},{max(w_off.values()):.4f}] sum={sum(w_off.values()):.8f}, "
        f"mm=[{min(w_mm.values()):.4f},{max(w_mm.values()):.4f}] sum={sum(w_mm.values()):.8f})",
        campaign_log,
    )
    return pool_names, w_off, w_mm


def build_train_search_v4_cmd(
    *,
    slot_paths: Sequence[str],
    init_ckpt: Path,
    pool_24_dir: Path,
    prior_payoff_path: Path,
    fork_stages_path: Path,
    save_dir: Path,
    log_file: Path,
    data_dir: str = "data",
) -> List[str]:
    # Gentle polish schedule off main_s15_search_v3.pt (NO `--reset-critic-farm-residuals-init`).
    return [
        PY_EXE, "-m", "rl.train_v5",
        "--data-dir", data_dir,
        "--map-paths", *list(slot_paths),
        "--init-ckpt", str(init_ckpt),
        "--league-dir", str(pool_24_dir),
        "--league-frac", "0.8462",
        "--payoff-json", str(prior_payoff_path),
        "--mode", "35",
        "--seed", str(SEED_V4),
        "--pfsp-mode", "nash_adapt",
        "--pfsp-k-sim", "8",
        "--pfsp-switch-every", "1",
        "--pfsp-offside-slots", "2",
        "--pfsp-continuous-severity",
        "--pfsp-nash-min-floor", "0.02",
        "--pfsp-nash-single-cap", "0.18",
        "--pfsp-nash-min-explore", "30",
        "--pfsp-offside-track",
        "--num-envs", "256",
        "--rollout-steps", "512",
        "--ppo-epochs", "2",
        "--minibatches", "8",
        "--lr", "4.5e-5",
        "--lr-end", "1.5e-5",
        "--critic-lr", "2.0e-4",
        "--ent-coef", "0.0010",
        "--ent-coef-end", "0.00030",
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
        "--updates", "400",
        "--save-every", "200",
        "--search-every", "15",
        "--search-roots", "16",
        "--search-k", "8",
        "--search-r", "8",
        "--search-h", "96",
        "--search-distill-steps", "2",
        "--force-macro-probe",
        "--save-dir", str(save_dir),
        "--run-name", "phase2_v4_main_s16_search_v4",
        "--log-file", str(log_file),
    ]


def export_s16_deploy_router(
    *,
    main_v4_ckpt: Path,
    indoor_pools_rescue_ckpt: Path,
    out_path: Path,
    indoor_pools_wr_pct: float,
    enable_indoor_pools_rescue: bool,
    campaign_log: Path,
) -> Dict[str, Any]:
    """
    Build a verified `v5_deploy_router_v1` JSON routing:
      - `offside` -> `main_s16_search_v4` (weight 1.0)
      - `default` (other 64/65 maps) -> `main_s16_search_v4` (weight 1.0)
      - `indoor_pools` -> `main_c11` (weight 1.0, 86% WR) when `enable_indoor_pools_rescue=True`
    """
    def _build_single_route(route_name: str, label: str, mem_name: str, ckpt_p: Path) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        abs_p = ckpt_p.resolve()
        info = inspect_checkpoint_cpu(abs_p, fallback_name=mem_name)
        port_p = _format_portable_path(abs_p, repo_root=REPO_ROOT)
        mem: Dict[str, Any] = {
            "name": mem_name,
            "weight": 1.0,
            "weight_pct": 100.0,
            "raw_weight": 1.0,
            "path": port_p,
            "abs_path": str(abs_p).replace("\\", "/"),
            **info,
        }
        route_env, _ = validate_members_compatibility(
            [mem],
            allow_version_mismatch=True,
            strict_sim_hash=False,
            payoff_env=None,
            emit_warnings=False,
        )
        route_node = {
            "route_name": route_name,
            "label": label,
            "source_weights_key": "single_ckpt",
            "weights_sum": 1.0,
            "weight_drift": 0.0,
            "eff_support": 1.0,
            "num_active_members": 1,
            "env": route_env,
            "weights": {mem_name: 1.0},
            "paths": {mem_name: mem["path"]},
            "members": [mem],
        }
        return route_node, mem

    off_node, off_mem = _build_single_route("offside", "offside", "main_s16_search_v4", main_v4_ckpt)
    def_node, def_mem = _build_single_route("default", "multimap", "main_s16_search_v4", main_v4_ckpt)

    routes: Dict[str, Any] = {
        "offside": off_node,
        "default": def_node,
    }
    exact_map_routes = ["offside"]
    all_members: List[Tuple[str, Dict[str, Any]]] = [("offside", off_mem), ("default", def_mem)]

    if enable_indoor_pools_rescue:
        ip_node, ip_mem = _build_single_route("indoor_pools", "indoor_pools", "main_c11", indoor_pools_rescue_ckpt)
        routes["indoor_pools"] = ip_node
        exact_map_routes.append("indoor_pools")
        all_members.append(("indoor_pools", ip_mem))

    tagged_members = []
    for r_prefix, m in all_members:
        t = dict(m)
        t["name"] = f"{r_prefix}:{m['name']}"
        tagged_members.append(t)
    combined_env, warns = validate_members_compatibility(
        tagged_members,
        allow_version_mismatch=True,
        strict_sim_hash=False,
        payoff_env=None,
        emit_warnings=False,
    )
    unique_paths = {m["abs_path"] for _, m in all_members}
    router_payload: Dict[str, Any] = {
        "schema": ROUTER_SCHEMA,
        "created_utc": _utc_now(),
        "description": (
            "Phase-2 Search v4 66-map release router: main_s16_search_v4 across 65 maps "
            + ("+ main_c11 rescue route for indoor_pools (86% WR)." if enable_indoor_pools_rescue else "(single champion across all 66 maps).")
        ),
        "routing_policy": {
            "exact_map_routes": exact_map_routes,
            "fallback_route": "default",
            "default_route_alias": "multimap",
            "indoor_pools_rescue_enabled": bool(enable_indoor_pools_rescue),
            "main_s16_search_v4_indoor_pools_wr_pct": round(float(indoor_pools_wr_pct), 2),
        },
        "env": combined_env,
        "routes": routes,
        "dedup_checkpoint_count": len(unique_paths),
        "total_route_member_slots": len(all_members),
        "warnings": warns,
    }
    _write_json_atomic(out_path, router_payload)

    check_code = "\n".join([
        "import json, os",
        "os.environ['CUDA_VISIBLE_DEVICES'] = ''",
        "from btdb_live.v5_adapter import V5LiveAgent",
        f"a = V5LiveAgent(router_json=r'{out_path}', map_slug='offside', device='cpu', deterministic=True, seed=2026)",
        "res = {'unique_models': a.num_unique_loaded_models, 'routes': {}}",
        "for m in ('offside', 'indoor_pools', 'bloon_circles', 'mondrian'):",
        "    a.set_map(m)",
        "    res['routes'][m] = {'route': a.active_route, 'label': a.active_route_label, 'member': a.active_member.name}",
        "print(json.dumps(res))",
    ])
    proc = subprocess.run([PY_EXE, "-c", check_code], cwd=str(REPO_ROOT), capture_output=True, text=True, check=True)
    smoke = json.loads(proc.stdout.strip().splitlines()[-1])
    router_payload["cpu_route_switch_smoke"] = smoke
    _write_json_atomic(out_path, router_payload)
    _log(
        f"Exported deploy_router_s16_release -> {out_path} | unique_models={smoke['unique_models']} | routes={smoke['routes']}",
        campaign_log,
    )
    return router_payload


def evaluate_graduation_scorecard(summary: Mapping[str, Any]) -> Dict[str, Any]:
    """
    Unrelaxed single-model Phase-2 Search v4 graduation scorecard:
      - Gate 1 (H2H): beats Arm A u422 AND holds >= 50% (or beats) main_s15_search_v3 & main_s14_search_v2
      - Gate 2 (Full 3-Seed x 400u + 24-Opp Pool Exploitability):
          official `evaluate_single_policy_verdict(threshold=68.0)` PASS (all 24 pool Offside <= 68%,
          all 3 fresh 400u Offside <= 68%, all 12 fresh 400u 24-map iterates <= 68%)
      - Gate 3 (Zero Core Regressions):
          TRAIN_R14 >= 96.5% (worst >= 88%), OOD25 >= 92.5% AND >= Arm A (96.52%) - 1.5pp (95.02%),
          Offside DfaRef >= 97%, R13P >= 96%, M4 mean >= 88% & M4 worst >= 75%, M5 3/3 PASS
      - Gate 4 (Critic, Search Telemetry & 66-Map Live Integrity):
          Mondrian 3-0->4-0 BRF dV_net > 0, Offside A_pre20 0-0->0-1 dV_net <= 0,
          Q_spread > 0.02, KL_after < KL_before, 0 NaNs, 66-map btdb_live 5/5 PASS
    """
    h2h = summary["direct_h2h"]
    mm_v4 = summary["multimap_eval"]["main_s16_search_v4"]
    off_v4 = summary["offside_eval"]["main_s16_search_v4"]
    verdict_official = summary["exploitability_audit"]["official_verdict_68"]
    diag = summary["diagnostics"]
    st = summary["training"]["main_s16_search_v4"]["search_telemetry"]
    v66 = summary["verify_66map_search_v4"]

    arm_a_ood25 = 96.52
    ab_sum_p = REPO_ROOT / AB_SUMMARY_REL
    if ab_sum_p.is_file():
        ab_sum = json.loads(ab_sum_p.read_text(encoding="utf-8"))
        arm_a_ood25 = float(((ab_sum.get("multimap_eval") or {}).get("arm_a_u422") or {}).get("ood25_mean_wr", 96.52))

    vs_v3_mm = h2h["v4_vs_v3_mm24"]
    vs_v3_off = h2h["v4_vs_v3_off"]
    vs_v3_ood = h2h["v4_vs_v3_ood25"]
    vs_v2_mm = h2h["v4_vs_v2_mm24"]
    vs_v2_off = h2h["v4_vs_v2_off"]
    vs_a_mm = h2h["v4_vs_arm_a_u422_mm24"]
    vs_a_off = h2h["v4_vs_arm_a_u422_off"]

    ci_a_mm = vs_a_mm.get("paired_ci95_pct") or [0.0, 0.0]
    g1_beats_a = (
        (float(vs_a_mm["wr_pct"]) >= 52.0 and float(ci_a_mm[0]) > 50.0)
        or (
            float(vs_a_mm["wr_pct"]) >= 50.0
            and float(vs_a_off["wr_pct"]) >= 50.0
            and 0.5 * (float(vs_a_mm["wr_pct"]) + float(vs_a_off["wr_pct"])) >= 52.5
        )
    ) and float(vs_a_off["wr_pct"]) >= 48.0
    g1_competitive_v2 = (
        0.5 * (float(vs_v2_mm["wr_pct"]) + float(vs_v2_off["wr_pct"])) >= 50.0
        and float(vs_v2_mm["wr_pct"]) >= 48.0
        and float(vs_v2_off["wr_pct"]) >= 48.0
    )
    g1_competitive_v3 = (
        0.5 * (float(vs_v3_mm["wr_pct"]) + float(vs_v3_off["wr_pct"])) >= 50.0
        and float(vs_v3_mm["wr_pct"]) >= 48.0
        and float(vs_v3_off["wr_pct"]) >= 48.0
    )
    gate1_pass = bool(g1_beats_a and g1_competitive_v2 and g1_competitive_v3)

    gate2_pass = bool(verdict_official.get("passed", False))

    g3_train = float(mm_v4["train_r14_mean_wr"]) >= 96.5 and float(mm_v4["train_r14_worst_wr"]) >= 88.0
    g3_ood_abs = float(mm_v4["ood25_mean_wr"]) >= 92.5
    g3_ood_rel = float(mm_v4["ood25_mean_wr"]) >= (arm_a_ood25 - 1.5)
    g3_off = (
        float(off_v4["dfa_ref_wr"]) >= 97.0
        and float(off_v4["r13_punisher_wr"]) >= 96.0
        and float(off_v4["m4_mean_wr"]) >= 88.0
        and float(off_v4["m4_worst_wr"]) >= 75.0
        and bool(off_v4["m5_all_3_pass"])
    )
    gate3_pass = bool(g3_train and g3_ood_abs and g3_ood_rel and g3_off)

    brf_dv = float(diag["check1c_mondrian_brf30_gz03_critic_dv"]["brf_30_to_40"]["models"]["main_s16_search_v4"]["dV_net"]["mean"])
    gz_dv = float(diag["check1c_mondrian_brf30_gz03_critic_dv"]["gz_03_to_04"]["models"]["main_s16_search_v4"]["dV_net"]["mean"])
    pre20_01_dv = float(diag["check1_critic_dv_offside"]["models"]["main_s16_search_v4"]["farm_00_to_01"]["dV_net"]["mean"])
    r7_01_dv = float(diag["check1b_offside_r7_x0_to_x1_dv"]["r7_00_to_01"]["models"]["main_s16_search_v4"]["dV_net"]["mean"])
    g4_critic = (brf_dv > 0.0 and pre20_01_dv <= 0.0)
    g4_search = (
        int(st.get("count", 0)) > 0
        and float(st.get("q_spread_mean_avg", 0.0)) > 0.02
        and float(st.get("kl_after_avg", 99.0)) < float(st.get("kl_before_avg", 0.0))
        and int(st.get("nan_lines", 1)) == 0
    )
    g4_live = bool(v66.get("all_passed", False))
    gate4_pass = bool(g4_critic and g4_search and g4_live)

    all_4_pass = bool(gate1_pass and gate2_pass and gate3_pass and gate4_pass)
    verdict = "GRADUATE & PROMOTE main_s16_search_v4" if all_4_pass else "DO NOT PROMOTE UNCONDITIONALLY (See Failed Sub-Checks)"
    return {
        "gate1_direct_h2h": {
            "passed": gate1_pass,
            "beats_arm_a_u422": g1_beats_a,
            "beats_or_matches_v2": g1_competitive_v2,
            "beats_or_matches_v3": g1_competitive_v3,
            "v4_vs_v3_mm24": float(vs_v3_mm["wr_pct"]),
            "v4_vs_v3_off": float(vs_v3_off["wr_pct"]),
            "v4_vs_v3_ood25": float(vs_v3_ood["wr_pct"]),
            "v4_vs_v2_mm24": float(vs_v2_mm["wr_pct"]),
            "v4_vs_v2_off": float(vs_v2_off["wr_pct"]),
            "v4_vs_arm_a_mm24": float(vs_a_mm["wr_pct"]),
            "v4_vs_arm_a_off": float(vs_a_off["wr_pct"]),
        },
        "gate2_full_3seed_400u_exploitability": {
            "passed": gate2_pass,
            "official_status": str(verdict_official.get("status", "FAIL")),
            "known_pool_plus_fresh_off_max_wr": float(verdict_official.get("known_pool_max_wr", 100.0)),
            "known_pool_plus_fresh_off_worst": str(verdict_official.get("known_pool_worst_attacker", "")),
            "fresh_3seed_mm24_max_wr": float(verdict_official.get("fresh_exploit_max_wr", 100.0)),
            "fresh_3seed_mm24_mean_wr": float(verdict_official.get("fresh_exploit_mean_best_iterate_wr", 100.0)),
            "effective_worst_attacker_wr": float(verdict_official.get("effective_worst_attacker_wr", 100.0)),
            "effective_worst_attacker_name": str(verdict_official.get("effective_worst_attacker_name", "")),
        },
        "gate3_core_benchmarks": {
            "passed": gate3_pass,
            "train_r14_ok": g3_train,
            "ood25_abs_ok": g3_ood_abs,
            "ood25_rel_ok": g3_ood_rel,
            "arm_a_ood25_ref": arm_a_ood25,
            "ood25_rel_bar": round(arm_a_ood25 - 1.5, 2),
            "offside_full_ok": g3_off,
            "train_r14_wr": float(mm_v4["train_r14_mean_wr"]),
            "train_r14_worst_wr": float(mm_v4["train_r14_worst_wr"]),
            "ood25_wr": float(mm_v4["ood25_mean_wr"]),
            "ood25_worst_map": str(mm_v4["ood25_worst_map"]),
            "ood25_worst_wr": float(mm_v4["ood25_worst_wr"]),
            "dfa_ref_wr": float(off_v4["dfa_ref_wr"]),
            "r13_punisher_wr": float(off_v4["r13_punisher_wr"]),
            "m4_mean_wr": float(off_v4["m4_mean_wr"]),
            "m4_worst_member": str(off_v4["m4_worst_member"]),
            "m4_worst_wr": float(off_v4["m4_worst_wr"]),
            "m5_passed_count": int(off_v4["m5_passed_count"]),
        },
        "gate4_critic_search_live": {
            "passed": gate4_pass,
            "critic_ok": g4_critic,
            "search_ok": g4_search,
            "live_66map_ok": g4_live,
            "mondrian_brf_dv": brf_dv,
            "mondrian_gz_dv": gz_dv,
            "offside_pre20_00_to_01_dv": pre20_01_dv,
            "offside_r7_00_to_01_dv": r7_01_dv,
            "q_spread_mean": float(st.get("q_spread_mean_avg", 0.0)),
            "kl_before_avg": float(st.get("kl_before_avg", 0.0)),
            "kl_after_avg": float(st.get("kl_after_avg", 0.0)),
            "nan_lines": int(st.get("nan_lines", -1)),
        },
        "all_4_gates_passed": all_4_pass,
        "verdict": verdict,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Phase-2 Search v4 Grand-Slam Graduation & 66-Map Release Orchestrator.")
    ap.add_argument("--ckpt-root", type=str, default="checkpoints_phase2_v4")
    ap.add_argument("--log-root", type=str, default="logs/phase2_search_v4")
    ap.add_argument("--data-dir", type=str, default="data")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--skip-prune", action="store_true")
    args = ap.parse_args(argv)

    ckpt_root = REPO_ROOT / args.ckpt_root
    log_root = REPO_ROOT / args.log_root
    ckpt_root.mkdir(parents=True, exist_ok=True)
    log_root.mkdir(parents=True, exist_ok=True)
    campaign_log = log_root / "campaign.log"

    init_ckpt = REPO_ROOT / INIT_CKPT_REL
    main_s14_v2 = REPO_ROOT / MAIN_S14_V2_REL
    arm_a_u422 = REPO_ROOT / ARM_A_U422_REL
    arm_b_v1 = REPO_ROOT / ARM_B_V1_REL
    main_c13 = REPO_ROOT / MAIN_C13_REL
    main_c11 = REPO_ROOT / MAIN_C11_REL
    pool_21_dir = REPO_ROOT / POOL_21_REL
    audit_s1_main_s15 = REPO_ROOT / AUDIT_S1_MAIN_S15_REL
    audit_s3_rush_s15 = REPO_ROOT / AUDIT_S3_RUSH_S15_REL
    fork_stages_path = REPO_ROOT / FORK_STAGES_REL

    for req_p in (
        init_ckpt, main_s14_v2, arm_a_u422, arm_b_v1, main_c13, main_c11,
        audit_s1_main_s15, audit_s3_rush_s15, fork_stages_path,
    ):
        if not req_p.is_file():
            raise FileNotFoundError(f"Required input missing: {req_p}")

    slot_paths, unique_paths, leak_audit = validate_training_pool(maps_dir=str(Path(args.data_dir) / "maps"))
    offside_map = resolve_map_paths(["offside"], maps_dir=str(Path(args.data_dir) / "maps"))
    ood25_paths = resolve_map_paths(OOD25, maps_dir=str(Path(args.data_dir) / "maps"))

    pool_24_dir = ckpt_root / "pool_24"
    prior_payoff_path = log_root / "prior_payoff_24.json"
    pool_names, w_off, w_mm = build_pool_24_and_prior_payoff(
        pool_24_dir=pool_24_dir,
        prior_payoff_path=prior_payoff_path,
        pool_21_dir=pool_21_dir,
        main_s15_v3_path=init_ckpt,
        audit_s1_main_s15_path=audit_s1_main_s15,
        audit_s3_rush_s15_path=audit_s3_rush_s15,
        campaign_log=campaign_log,
    )

    train_dir = ckpt_root / "main_s16_search_v4"
    train_log = log_root / "train_main_s16_search_v4.log"
    main_v4_latest = train_dir / "latest.pt"
    main_v4_release = ckpt_root / "main_s16_search_v4.pt"

    train_cmd = build_train_search_v4_cmd(
        slot_paths=slot_paths,
        init_ckpt=init_ckpt,
        pool_24_dir=pool_24_dir,
        prior_payoff_path=prior_payoff_path,
        fork_stages_path=fork_stages_path,
        save_dir=train_dir,
        log_file=train_log,
        data_dir=args.data_dir,
    )

    if args.dry_run:
        assert abs(sum(w_off.values()) - 1.0) < 1e-6
        assert abs(sum(w_mm.values()) - 1.0) < 1e-6
        assert all(0.02 - 1e-6 <= v <= 0.18 + 1e-6 for v in w_off.values())
        assert all(0.02 - 1e-6 <= v <= 0.18 + 1e-6 for v in w_mm.values())
        assert abs(w_off["audit_s1_main_s14"] - 0.18) < 1e-6
        assert w_off["audit_s3_rush_s14"] >= 0.08 - 1e-6
        assert w_off["audit_s3_rush_c13"] >= 0.08 - 1e-6
        assert w_off["offside_s18_rush_defender"] >= 0.08 - 1e-6
        assert len(pool_names) == 24
        assert len(leak_audit["offending_slugs"]) == 0
        assert "--reset-critic-farm-residuals-init" not in train_cmd
        print(json.dumps({
            "dry_run": "PASS",
            "seed": SEED_V4,
            "init_ckpt": str(init_ckpt),
            "pool_24_count": len(pool_names),
            "pool_24_names": pool_names,
            "weights_off": w_off,
            "weights_mm": w_mm,
            "train_slots": leak_audit["total_slots"],
            "unique_train_maps": leak_audit["unique_maps"],
            "ood25_leakage": len(leak_audit["offending_slugs"]),
            "train_cmd_len": len(train_cmd),
        }, indent=2))
        return 0

    # =========================================================================
    # Stage 1: Train main_s16_search_v4 (400u, gentle LR, --search-every 15, distill=2)
    # =========================================================================
    train_meta_path = log_root / "train_meta.json"
    train_meta: Dict[str, Any] = (
        json.loads(train_meta_path.read_text(encoding="utf-8")) if train_meta_path.is_file() else {}
    )
    if not main_v4_latest.is_file():
        _log("=== STAGE 1: Training main_s16_search_v4 (400u, pool_24, gentle LR, search_every=15, distill=2) ===", campaign_log)
        t_wall = _run_cmd(train_cmd, label="train:main_s16_search_v4")
        train_meta["main_s16_search_v4"] = {
            "updates": 400,
            "wall_s": t_wall,
            "completed_utc": _utc_now(),
            "init_ckpt": INIT_CKPT_REL,
            "ckpt_u200": str(train_dir / "ckpt_u200.pt"),
            "ckpt_u400": str(train_dir / "ckpt_u400.pt"),
            "latest": str(main_v4_latest),
            "release_ckpt": str(main_v4_release),
            "log_file": str(train_log),
        }
        _write_json_atomic(train_meta_path, train_meta)
    if not main_v4_release.is_file() or main_v4_release.stat().st_mtime < main_v4_latest.stat().st_mtime:
        shutil.copy2(main_v4_latest, main_v4_release)

    search_telem = parse_search_telemetry(train_log)
    train_meta.setdefault("main_s16_search_v4", {})["search_telemetry"] = search_telem
    train_meta["main_s16_search_v4"]["nan_lines"] = count_nan_lines(train_log)
    _write_json_atomic(train_meta_path, train_meta)
    _log(
        f"Training done: wall={train_meta['main_s16_search_v4'].get('wall_s')}s | "
        f"search_rounds={search_telem['count']} | Q_spread={search_telem.get('q_spread_mean_avg')} | "
        f"KL={search_telem.get('kl_before_avg')}->{search_telem.get('kl_after_avg')} | "
        f"NaNs={train_meta['main_s16_search_v4']['nan_lines']}",
        campaign_log,
    )
    if search_telem["count"] == 0:
        raise RuntimeError(f"main_s16_search_v4 completed with 0 [SEARCH U...] rounds! Check {train_log}")

    # =========================================================================
    # Stage 2A: Direct Paired Mirrored H2H (vs main_s15_search_v3, main_s14_search_v2, Arm A u422)
    # =========================================================================
    direct_h2h_path = log_root / "direct_h2h.json"
    if direct_h2h_path.is_file():
        direct_h2h = json.loads(direct_h2h_path.read_text(encoding="utf-8"))
    else:
        _log("=== STAGE 2A: Direct Paired Mirrored H2H (vs main_s15_search_v3, main_s14_search_v2, Arm A u422) ===", campaign_log)
        direct_pairs = [
            {"label": "v4_vs_v3_mm24", "ckpt_a": str(main_v4_release), "ckpt_b": str(init_ckpt), "map_paths": list(unique_paths), "n_games": 384, "batch_size": 192, "seed": SEED_V4 + 101},
            {"label": "v4_vs_v3_off", "ckpt_a": str(main_v4_release), "ckpt_b": str(init_ckpt), "map_paths": list(offside_map), "n_games": 400, "batch_size": 200, "seed": SEED_V4 + 102},
            {"label": "v4_vs_v3_ood25", "ckpt_a": str(main_v4_release), "ckpt_b": str(init_ckpt), "map_paths": list(ood25_paths), "n_games": 200, "batch_size": 100, "seed": SEED_V4 + 103},
            {"label": "v4_vs_v2_mm24", "ckpt_a": str(main_v4_release), "ckpt_b": str(main_s14_v2), "map_paths": list(unique_paths), "n_games": 240, "batch_size": 120, "seed": SEED_V4 + 104},
            {"label": "v4_vs_v2_off", "ckpt_a": str(main_v4_release), "ckpt_b": str(main_s14_v2), "map_paths": list(offside_map), "n_games": 200, "batch_size": 100, "seed": SEED_V4 + 105},
            {"label": "v4_vs_arm_a_u422_mm24", "ckpt_a": str(main_v4_release), "ckpt_b": str(arm_a_u422), "map_paths": list(unique_paths), "n_games": 240, "batch_size": 120, "seed": SEED_V4 + 106},
            {"label": "v4_vs_arm_a_u422_off", "ckpt_a": str(main_v4_release), "ckpt_b": str(arm_a_u422), "map_paths": list(offside_map), "n_games": 200, "batch_size": 100, "seed": SEED_V4 + 107},
        ]
        direct_h2h = run_h2h_pairs_chunked(
            direct_pairs, work_dir=log_root / "h2h", tag="direct_v4", data_dir=args.data_dir, log_file=campaign_log
        )
        _write_json_atomic(direct_h2h_path, direct_h2h)
    _log(
        f"Direct H2H: vs v3 mm24={direct_h2h['v4_vs_v3_mm24']['wr_pct']:.2f}% "
        f"off={direct_h2h['v4_vs_v3_off']['wr_pct']:.2f}% ood25={direct_h2h['v4_vs_v3_ood25']['wr_pct']:.2f}% | "
        f"vs v2 mm24={direct_h2h['v4_vs_v2_mm24']['wr_pct']:.2f}% off={direct_h2h['v4_vs_v2_off']['wr_pct']:.2f}% | "
        f"vs Arm A mm24={direct_h2h['v4_vs_arm_a_u422_mm24']['wr_pct']:.2f}% off={direct_h2h['v4_vs_arm_a_u422_off']['wr_pct']:.2f}%",
        campaign_log,
    )

    # =========================================================================
    # Stage 2B: TRAIN_R14 (1,600g) + OOD25 (2,500g, --ood-games 50, --max-ticks 28000)
    # =========================================================================
    mm_json_path = log_root / "eval_multimap_search_v4.json"
    if not mm_json_path.is_file():
        _log("=== STAGE 2B: TRAIN_R14 + OOD25 (--ood-games 50, --max-ticks 28000) ===", campaign_log)
        _run_cmd(
            [
                PY_EXE, str(REPO_ROOT / "scripts" / "eval_r14_multimap_suite.py"),
                "--ckpts", f"main_s16_search_v4={main_v4_release}",
                "--suites", "train_r14,ood25",
                "--ood-games", "50",
                "--batch-size", "128",
                "--max-ticks", "28000",
                "--data-dir", args.data_dir,
                "--seed", str(SEED_V4 + 201),
                "--out-json", str(mm_json_path),
                "--out-md", str(log_root / "eval_multimap_search_v4.md"),
            ],
            log_path=log_root / "eval_multimap_search_v4.log",
            label="multimap:main_s16_search_v4",
        )
    mm_raw = json.loads(mm_json_path.read_text(encoding="utf-8"))
    mm_summary = summarize_multimap_eval(mm_raw)
    ood_per_map = ((((mm_raw.get("subjects") or [{}])[0]).get("suites") or {}).get("ood25") or {}).get("per_map") or {}
    indoor_pools_wr = float(((ood_per_map.get("indoor_pools") or {}).get("combined") or {}).get("wr_pct", 0.0))
    wizard_keep_wr = float(((ood_per_map.get("wizard_s_keep") or {}).get("combined") or {}).get("wr_pct", 0.0))
    the_rift_wr = float(((ood_per_map.get("the_rift") or {}).get("combined") or {}).get("wr_pct", 0.0))
    mm_summary["indoor_pools_wr"] = indoor_pools_wr
    mm_summary["wizard_s_keep_wr"] = wizard_keep_wr
    mm_summary["the_rift_wr"] = the_rift_wr
    _log(
        f"MultiMap: TRAIN_R14={mm_summary['train_r14_mean_wr']:.2f}% "
        f"(worst {mm_summary['train_r14_worst_map']} {mm_summary['train_r14_worst_wr']:.1f}%) | "
        f"OOD25={mm_summary['ood25_mean_wr']:.2f}% (OOD9={mm_summary['ood9_mean_wr']:.2f}%, "
        f"indoor_pools={indoor_pools_wr:.1f}%, wizard_s_keep={wizard_keep_wr:.1f}%, the_rift={the_rift_wr:.1f}%)",
        campaign_log,
    )

    # =========================================================================
    # Stage 2C: Offside Full Acceptance Suite (--tier full, 9,800g, --max-ticks 28000)
    # =========================================================================
    off_json_path = log_root / "eval_offside_full_search_v4.json"
    if not off_json_path.is_file():
        _log("=== STAGE 2C: Offside Full Acceptance Suite (9,800g, --max-ticks 28000) ===", campaign_log)
        _run_cmd(
            [
                PY_EXE, str(REPO_ROOT / "scripts" / "eval_offside_farm_suite.py"),
                "--ckpt", str(main_v4_release),
                "--tier", "full",
                "--max-ticks", "28000",
                "--data-dir", args.data_dir,
                "--seed", str(SEED_V4 + 301),
                "--out-json", str(off_json_path),
                "--out-md", str(log_root / "eval_offside_full_search_v4.md"),
            ],
            log_path=log_root / "eval_offside_full_search_v4.log",
            label="offside_full:main_s16_search_v4",
        )
    off_raw = json.loads(off_json_path.read_text(encoding="utf-8"))
    off_summary = _extract_offside_details(off_raw)
    m4_matches = (((off_raw.get("modules") or {}).get("m4_v5_gauntlet") or {}).get("matches") or {})
    if isinstance(m4_matches, list):
        m4_by_lbl = {str(m.get("label", m.get("opponent", ""))): m for m in m4_matches}
    else:
        m4_by_lbl = dict(m4_matches)
    tj_rec = m4_by_lbl.get("r17_s3_tempo_jugg") or {}
    tempo_jugg_m4_wr = float(tj_rec.get("score_pct", tj_rec.get("wr_pct", 0.0)))
    off_summary["r17_s3_tempo_jugg_wr"] = tempo_jugg_m4_wr
    _log(
        f"Offside Full: DfaRef={off_summary['dfa_ref_wr']:.2f}% R13P={off_summary['r13_punisher_wr']:.2f}% "
        f"M2={off_summary['m2_10bot_macro_wr']:.2f}% M4={off_summary['m4_mean_wr']:.2f}% "
        f"(worst {off_summary['m4_worst_member']} {off_summary['m4_worst_wr']:.2f}%, "
        f"r17_s3_tempo_jugg={tempo_jugg_m4_wr:.2f}%) M5={off_summary['m5_passed_count']}/3",
        campaign_log,
    )

    # =========================================================================
    # Stage 2D: All 24 Pool Opponents H2H (100g Offside all 24 + 120g 24-map top threats)
    # =========================================================================
    pool_h2h_path = log_root / "pool24_h2h.json"
    if pool_h2h_path.is_file():
        pool24_h2h = json.loads(pool_h2h_path.read_text(encoding="utf-8"))
    else:
        _log("=== STAGE 2D: All 24 Pool Opponents H2H (100g Offside all 24 + 120g 24-map top-8+) ===", campaign_log)
        off_pairs = [
            {
                "label": nm,
                "ckpt_a": str(pool_24_dir / f"{nm}.pt"),
                "ckpt_b": str(main_v4_release),
                "map_paths": list(offside_map),
                "n_games": 100,
                "batch_size": 100,
                "seed": SEED_V4 + 400 + i,
            }
            for i, nm in enumerate(pool_names)
        ]
        off_res = run_h2h_pairs_chunked(
            off_pairs, work_dir=log_root / "h2h", tag="pool24_off", data_dir=args.data_dir, log_file=campaign_log
        )
        off_wrs = {nm: round(float(r["wr_pct"]), 2) for nm, r in off_res.items()}
        top6_off = [nm for nm, _ in sorted(off_wrs.items(), key=lambda kv: kv[1], reverse=True)[:6]]
        mm_targets = [nm for nm in dict.fromkeys(list(TOP_MM_THREATS_MANDATORY) + top6_off) if nm in pool_names]
        mm_pairs = [
            {
                "label": nm,
                "ckpt_a": str(pool_24_dir / f"{nm}.pt"),
                "ckpt_b": str(main_v4_release),
                "map_paths": list(unique_paths),
                "n_games": 120,
                "batch_size": 120,
                "seed": SEED_V4 + 500 + i,
            }
            for i, nm in enumerate(mm_targets)
        ]
        mm_res = run_h2h_pairs_chunked(
            mm_pairs, work_dir=log_root / "h2h", tag="pool24_mm", data_dir=args.data_dir, log_file=campaign_log
        )
        worst_off_nm = max(off_wrs, key=lambda k: off_wrs[k])
        mm_wrs = {nm: round(float(r["wr_pct"]), 2) for nm, r in mm_res.items()}
        worst_mm_nm = max(mm_wrs, key=lambda k: mm_wrs[k]) if mm_wrs else ""
        pool24_h2h = {
            "pool_count": len(pool_names),
            "offside_max_wr": float(off_wrs[worst_off_nm]),
            "offside_worst_opp": worst_off_nm,
            "offside_mean_wr": round(sum(off_wrs.values()) / len(off_wrs), 2),
            "offside_wrs": off_wrs,
            "offside_h2h": off_res,
            "mm24_max_wr": float(mm_wrs[worst_mm_nm]) if worst_mm_nm else 0.0,
            "mm24_worst_opp": worst_mm_nm,
            "mm24_targets": mm_targets,
            "mm24_wrs": mm_wrs,
            "mm24_h2h": mm_res,
        }
        _write_json_atomic(pool_h2h_path, pool24_h2h)
    _log(
        f"Pool-24 H2H: Offside max={pool24_h2h['offside_max_wr']:.2f}% ({pool24_h2h['offside_worst_opp']}), "
        f"audit_s1_main_s14={pool24_h2h['offside_wrs'].get('audit_s1_main_s14', -1):.2f}%, "
        f"mean={pool24_h2h['offside_mean_wr']:.2f}% | "
        f"MM24 max={pool24_h2h['mm24_max_wr']:.2f}% ({pool24_h2h['mm24_worst_opp']})",
        campaign_log,
    )

    # =========================================================================
    # Stage 2E: Critic & BRF/GZ Diagnostics + 160g Long-4 Cash-Ready Fork Rollout
    # =========================================================================
    diag_path = log_root / "diagnostics.json"
    if not diag_path.is_file():
        _log("=== STAGE 2E: Critic & BRF/GZ Diagnostics + 160g Long-4 Cash-Ready Fork Rollout ===", campaign_log)
        diag_job = log_root / "diag_job.json"
        _write_json_atomic(diag_job, {
            "data_dir": args.data_dir,
            "long4_archive": LONG4_ARCHIVE_REL,
            "out_json": str(diag_path),
            "checkpoints": {
                "main_c13": str(main_c13),
                "arm_a_u422": str(arm_a_u422),
                "arm_b_u400": str(arm_b_v1),
                "main_s14_search_v2": str(main_s14_v2),
                "main_s15_search_v3": str(init_ckpt),
                "main_s16_search_v4": str(main_v4_release),
            },
        })
        _run_cmd(
            [PY_EXE, str(REPO_ROOT / "scripts" / "run_phase2_search_ab.py"), "--diag-worker-json", str(diag_job)],
            log_path=log_root / "diagnostics.log",
            label="diagnostics:critic_brf_long4",
        )
    diagnostics = json.loads(diag_path.read_text(encoding="utf-8"))

    # =========================================================================
    # Stage 2F: FULL Apples-to-Apples 3-Seed x 400u Fresh Exploitability Audit
    # =========================================================================
    audit_path = log_root / "exploitability_audit_3seed_400u.json"
    if audit_path.is_file():
        exploitability_audit = json.loads(audit_path.read_text(encoding="utf-8"))
    else:
        _log("=== STAGE 2F: FULL 3-Seed x 400u Fresh Exploitability Audit (s1_main, s2_cross, s3_rush) ===", campaign_log)
        audit_seeds_3: Tuple[Tuple[str, Path], ...] = (
            ("s1_main", main_v4_release),
            ("s2_cross", REPO_ROOT / "checkpoints_offside_farm_s18/exp_farm18_cross/latest.pt"),
            ("s3_rush", REPO_ROOT / "checkpoints_offside_farm_s18/offside_s18_rush_defender/ckpt_u500.pt"),
        )
        for s_nm, s_p in audit_seeds_3:
            if not s_p.is_file():
                raise FileNotFoundError(f"Audit seed init missing for {s_nm}: {s_p}")

        target_dir = ckpt_root / "audit_target_main_s16_search_v4"
        target_dir.mkdir(parents=True, exist_ok=True)
        _link_or_copy(main_v4_release, target_dir / "main_s16_search_v4.pt")

        eval_mm_jobs: List[Dict[str, Any]] = []
        iter_paths: Dict[str, Path] = {}
        train_times: Dict[str, float] = {}
        for s_i, (s_nm, s_init) in enumerate(audit_seeds_3):
            s_dir = ckpt_root / f"audit_{s_nm}"
            s_log = log_root / f"audit_{s_nm}.log"
            if not (s_dir / "latest.pt").is_file():
                cmd_s = [
                    PY_EXE, "-m", "rl.train_v5",
                    "--data-dir", args.data_dir,
                    "--map-paths", *list(slot_paths),
                    "--save-dir", str(s_dir),
                    "--run-name", f"p2v4_audit_{s_nm}",
                    "--init-ckpt", str(s_init),
                    "--league-dir", str(target_dir),
                    "--league-frac", "1.0",
                    "--pfsp-mode", "uniform",
                    "--pfsp-k-sim", "1",
                    "--mode", "28",
                    "--updates", "400",
                    "--save-every", "100",
                    "--exploiter-early-stop-wr", "0.0",
                    "--seed", str(SEED_V4 + 1000 + s_i),
                    *BASE_PPO_FLAGS,
                    *EXPLOITER_PPO_FLAGS,
                    "--log-file", str(s_log),
                ]
                dt_s = _run_cmd(cmd_s, label=f"audit:{s_nm}:400u")
                train_times[s_nm] = dt_s
                _log(f"Audit {s_nm} (400u) trained ({dt_s:.1f}s)", campaign_log)
            for u in AUDIT_ITERATES_V4:
                it_p = s_dir / f"ckpt_u{u}.pt"
                if not it_p.is_file() and u == 400:
                    it_p = s_dir / "latest.pt"
                if not it_p.is_file():
                    raise FileNotFoundError(f"Expected audit iterate missing: {it_p}")
                lbl = f"{s_nm}:u{u}"
                iter_paths[lbl] = it_p
                eval_mm_jobs.append({
                    "label": lbl,
                    "ckpt_a": str(it_p),
                    "ckpt_b": str(main_v4_release),
                    "map_paths": list(unique_paths),
                    "n_games": 200,
                    "batch_size": 100,
                    "seed": SEED_V4 + 2000 + s_i * 100 + (u // 100),
                })

        mm_h2h = run_h2h_pairs_chunked(
            eval_mm_jobs, work_dir=log_root / "h2h", tag="audit_3seed_mm24", data_dir=args.data_dir, log_file=campaign_log
        )
        per_seed: Dict[str, Dict[str, Any]] = {}
        fresh_mm_wrs_for_verdict: Dict[str, Dict[str, float]] = {}
        off_jobs: List[Dict[str, Any]] = []
        for s_i, (s_nm, _) in enumerate(audit_seeds_3):
            it_map = {f"u{u}": mm_h2h[f"{s_nm}:u{u}"] for u in AUDIT_ITERATES_V4}
            fresh_mm_wrs_for_verdict[s_nm] = {k: round(float(v["wr_pct"]), 2) for k, v in it_map.items()}
            best_it = max(it_map, key=lambda k: float(it_map[k]["wr_pct"]))
            best_p = iter_paths[f"{s_nm}:{best_it}"]
            best_keep = ckpt_root / f"audit_{s_nm}" / f"best_{best_it}.pt"
            _link_or_copy(best_p, best_keep)
            per_seed[s_nm] = {
                "iterates_mm24": it_map,
                "best_iterate": best_it,
                "best_iterate_path": str(best_keep),
                "best_mm24_wr": round(float(it_map[best_it]["wr_pct"]), 2),
                "best_mm24_wdl": str(it_map[best_it]["wdl"]),
                "best_mm24_ci95": it_map[best_it].get("paired_ci95_pct"),
                "best_mm24_skew_pp": float(it_map[best_it].get("seat_skew_pp", 0.0)),
                "best_mm24_avg_round": float(it_map[best_it].get("avg_round", 0.0)),
                "train_wall_s": train_times.get(s_nm, 0.0),
            }
            off_jobs.append({
                "label": s_nm,
                "ckpt_a": str(best_p),
                "ckpt_b": str(main_v4_release),
                "map_paths": list(offside_map),
                "n_games": 100,
                "batch_size": 100,
                "seed": SEED_V4 + 2500 + s_i,
            })

        off_h2h = run_h2h_pairs_chunked(
            off_jobs, work_dir=log_root / "h2h", tag="audit_3seed_offside", data_dir=args.data_dir, log_file=campaign_log
        )
        fresh_off_wrs_for_verdict: Dict[str, float] = {}
        for s_nm, r_o in off_h2h.items():
            per_seed[s_nm]["best_offside"] = r_o
            per_seed[s_nm]["best_offside_wr"] = round(float(r_o["wr_pct"]), 2)
            fresh_off_wrs_for_verdict[s_nm] = round(float(r_o["wr_pct"]), 2)

        combined_known_off_wrs: Dict[str, float] = dict(pool24_h2h["offside_wrs"])
        for s_nm, w_off_fresh in fresh_off_wrs_for_verdict.items():
            combined_known_off_wrs[f"audit_{s_nm}_s16_offside"] = w_off_fresh

        official_verdict_68 = evaluate_single_policy_verdict(
            known_pool_attacker_wrs=combined_known_off_wrs,
            fresh_exploiter_wrs=fresh_mm_wrs_for_verdict,
            threshold=68.0,
            policy_name="main_s16_search_v4",
            wr_unit="pct",
            require_known_pool=True,
            min_fresh_seeds=3,
        )
        offside_only_verdict_68 = evaluate_single_policy_verdict(
            known_pool_attacker_wrs=dict(pool24_h2h["offside_wrs"]),
            fresh_exploiter_wrs=fresh_off_wrs_for_verdict,
            threshold=68.0,
            policy_name="main_s16_search_v4_offside",
            wr_unit="pct",
            require_known_pool=True,
            min_fresh_seeds=3,
        )

        mm_bests = [per_seed[s]["best_mm24_wr"] for s, _ in audit_seeds_3]
        off_bests = [per_seed[s]["best_offside_wr"] for s, _ in audit_seeds_3]
        exploitability_audit = {
            "updates_per_seed": 400,
            "iterates": [f"u{u}" for u in AUDIT_ITERATES_V4],
            "seeds": per_seed,
            "mm24_worst_wr": round(max(mm_bests), 2),
            "mm24_mean_wr": round(sum(mm_bests) / len(mm_bests), 2),
            "offside_worst_wr": round(max(off_bests), 2),
            "offside_mean_wr": round(sum(off_bests) / len(off_bests), 2),
            "official_verdict_68": official_verdict_68,
            "offside_only_verdict_68": offside_only_verdict_68,
        }
        _write_json_atomic(audit_path, exploitability_audit)
    _log(
        f"3-Seed x 400u Audit: 24m worst={exploitability_audit['mm24_worst_wr']:.2f}% "
        f"(mean {exploitability_audit['mm24_mean_wr']:.2f}%) | "
        f"Offside worst={exploitability_audit['offside_worst_wr']:.2f}% "
        f"(mean {exploitability_audit['offside_mean_wr']:.2f}%) | "
        f"Official Verdict (<=68%): {exploitability_audit['official_verdict_68']['status']} "
        f"(eff_worst={exploitability_audit['official_verdict_68']['effective_worst_attacker_wr']:.2f}% "
        f"via {exploitability_audit['official_verdict_68']['effective_worst_attacker_name']})",
        campaign_log,
    )

    # =========================================================================
    # Stage 2G: 66-Map btdb_live CPU Release Verification (Single Champion)
    # =========================================================================
    verify_v4_path = log_root / "verify_66map_search_v4.json"
    if not verify_v4_path.is_file():
        _log("=== STAGE 2G: 66-Map btdb_live CPU Release Verification (main_s16_search_v4.pt) ===", campaign_log)
        _run_cmd(
            [
                PY_EXE, str(REPO_ROOT / "scripts" / "verify_btdb_live_release.py"),
                "--v5-ckpt", str(main_v4_release),
                "--ticks-per-map", "10",
                "--out-json", str(verify_v4_path),
            ],
            log_path=log_root / "verify_66map_search_v4.log",
            label="verify_66map:main_s16_search_v4",
        )
    verify_v4_summary = _pack_verify("main_s16_search_v4", str(main_v4_release), verify_v4_path)
    _log(
        f"66-Map Single Verify: all_passed={verify_v4_summary['all_passed']} "
        f"p50={verify_v4_summary['g2_bench_66']['p50_ms']}ms p99={verify_v4_summary['g2_bench_66']['p99_ms']}ms",
        campaign_log,
    )

    # =========================================================================
    # Stage 2H: v5_deploy_router_v1 indoor_pools Rescue Export + 66-Map Verify
    # =========================================================================
    router_json_path = log_root / "deploy_router_s16_release.json"
    verify_router_path = log_root / "verify_66map_router_s16.json"
    enable_ip_rescue = bool(indoor_pools_wr < 80.0)
    router_meta = export_s16_deploy_router(
        main_v4_ckpt=main_v4_release,
        indoor_pools_rescue_ckpt=main_c11,
        out_path=router_json_path,
        indoor_pools_wr_pct=indoor_pools_wr,
        enable_indoor_pools_rescue=enable_ip_rescue,
        campaign_log=campaign_log,
    )
    if not verify_router_path.is_file():
        _log("=== STAGE 2H: 66-Map btdb_live CPU Release Verification (deploy_router_s16_release.json) ===", campaign_log)
        _run_cmd(
            [
                PY_EXE, str(REPO_ROOT / "scripts" / "verify_btdb_live_release.py"),
                "--v5-ensemble-json", str(router_json_path),
                "--ticks-per-map", "10",
                "--out-json", str(verify_router_path),
            ],
            log_path=log_root / "verify_66map_router_s16.log",
            label="verify_66map:router_s16",
        )
    verify_router_summary = _pack_verify("deploy_router_s16_release", str(router_json_path), verify_router_path)
    _log(
        f"66-Map Router Verify: all_passed={verify_router_summary['all_passed']} "
        f"p50={verify_router_summary['g2_bench_66']['p50_ms']}ms p99={verify_router_summary['g2_bench_66']['p99_ms']}ms",
        campaign_log,
    )

    # =========================================================================
    # Stage 2I: Disk Hygiene — Prune Intermediate ckpt_u100/u200/u300 in audit_*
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
                for pat in ("ckpt_u100.pt", "ckpt_u200.pt", "ckpt_u300.pt"):
                    for f in ad.glob(pat):
                        pruned_files += 1
                        pruned_bytes += f.stat().st_size
                        f.unlink()
    disk_usage = shutil.disk_usage(str(REPO_ROOT))
    free_gb = round(disk_usage.free / (1024 ** 3), 2)

    # Assemble complete summary.json
    summary: Dict[str, Any] = {
        "schema": "v5_phase2_search_v4_graduation_v1",
        "timestamp_utc": _utc_now(),
        "seed": SEED_V4,
        "init_ckpt": INIT_CKPT_REL,
        "release_ckpt": "checkpoints_phase2_v4/main_s16_search_v4.pt",
        "pool_24_count": len(pool_names),
        "pool_24_names": pool_names,
        "prior_weights_off": w_off,
        "prior_weights_mm": w_mm,
        "training": train_meta,
        "direct_h2h": direct_h2h,
        "multimap_eval": {"main_s16_search_v4": mm_summary},
        "offside_eval": {"main_s16_search_v4": off_summary},
        "pool24_h2h": pool24_h2h,
        "diagnostics": diagnostics,
        "exploitability_audit": exploitability_audit,
        "verify_66map_search_v4": verify_v4_summary,
        "deploy_router_s16": {
            "json_path": str(router_json_path),
            "indoor_pools_rescue_enabled": enable_ip_rescue,
            "dedup_checkpoint_count": router_meta["dedup_checkpoint_count"],
            "cpu_route_switch_smoke": router_meta.get("cpu_route_switch_smoke"),
            "verify_66map": verify_router_summary,
        },
        "disk_hygiene": {
            "pruned_files": pruned_files,
            "pruned_gb": round(pruned_bytes / (1024 ** 3), 3),
            "c_drive_free_gb": free_gb,
        },
    }
    summary["graduation_scorecard"] = evaluate_graduation_scorecard(summary)

    summary_path = log_root / "summary.json"
    _write_json_atomic(summary_path, summary)
    sc = summary["graduation_scorecard"]
    _log(
        f"=== PHASE-2 SEARCH V4 GRADUATION COMPLETE === Verdict: {sc['verdict']} | "
        f"G1={sc['gate1_direct_h2h']['passed']} G2={sc['gate2_full_3seed_400u_exploitability']['passed']} "
        f"G3={sc['gate3_core_benchmarks']['passed']} G4={sc['gate4_critic_search_live']['passed']} | "
        f"Pruned {pruned_files} files ({summary['disk_hygiene']['pruned_gb']:.2f} GB) | C: free={free_gb:.2f} GB",
        campaign_log,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
