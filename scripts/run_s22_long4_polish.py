"""
S22 Long-4 Endurance Polish & GZ-Floor Restoration Orchestrator
(`scripts/run_s22_long4_polish.py`).

Warm-starts from `checkpoints_s21_long4/main_s21_long4.pt` and runs a focused
`350u @ 48k`, `H=240` pure-RL polish on 100% Long-4 maps (`mondrian, vortex,
race_track, marsh`) designed to fix the two exact root causes behind Portfolio v2's
`HOLD_V1` verdict:

  1. Persistent Fork Floor (NO zero-floor GZ collapse!):
       - `brf_gz_ready` (`data/fork_archives/multimap_long4_brf_gz_ready_train.btdbarch`)
         held at a persistent ~`10%` floor all the way through `u350`
       - `r12_24_bridge` (`data/fork_archives/multimap_long4_r12_24_bridge_train.btdbarch`)
         annealed smoothly from `15% -> 5%`
       - Total fork prob anneals `25% -> 15%` (`75% -> 85%` pure R1), preserving
         `s21_long4`'s record BIA/BRF macro while keeping `GZ 0-3->0-4 >= 20%` and
         `BRF_42 >= 60%` alive through `u350` so Portfolio v3 LP can route 100%
         Long-Endurance weight without pairing `s20`.
  2. Expanded 6-Breaker + 4-Champion Zero-Rusher `pool_s22_long4` + Native Bot Anchor:
       - All 6 Long-4 endurance breakers (`rt_v2_long4_endurance` 0.18,
         `redteam_long4_endurance_s21` 0.18, `redteam_long4_endurance_s20` 0.16,
         `redteam_long4_endurance_s19` 0.10, `redteam_long4_endurance_s18` 0.08,
         `redteam_long4_endurance_s17` 0.06) + 4 macro champions (`main_s21_long4` 0.08,
         `main_s19_search_v7` 0.06, `main_s20_search_v8` 0.05, `main_s16_search_v4` 0.05)
         hardlinked into `checkpoints_s22_long4/pool_s22_long4/` (dynamically normalized).
       - Native `mode=35` (`81.25%` external neural + `18.75%` scripted bots:
         `GrandmasterDfaBot`, `DfaReferenceBot`, `ProFarmBot`, `R13AllOutPunisherBot`,
         `HardMeta`) keeps `vortex` & `mondrian` pinned `>= 98%` vs bots.
  3. Pure RL Invariants:
       `--sim2real --shaping 0.0 --kl-anchor-coef 0.0 --wait1-only --disable-reserve
       --no-dual-selfplay` (`forbid_subbrf_farm_p2 = False`, zero surgical resets,
       zero OOD25 leakage strictly enforced via `assert_zero_leakage`).

Resumable Evaluation Pipeline (`.done_*` markers under `logs/s22_long4_polish/`):
  - Step 0: Disk hygiene check, Zero-Leakage 100% Long-4 map validation, hardlinked
            `pool_s22_long4/`, regime-scoped PFSP weights JSON, persistent-floor
            `ForkStageScheduler` JSON (strictly validated via `rl.train_v5`).
  - Step 1: Train `350u @ 48k` (`H=240`, `mode=35`, `--save-every 50`), staging
            candidate iterates `checkpoints_s22_long4/ckpt_u{250,300,350}.pt`.
  - Step 2: Select best iterate across `{u250, u300, u350}` on:
              * 6-breaker Frozen Long-4 Gauntlet (`48k`)
              * Long-4 Bots (`Grandmaster`, `ProFarm`, `DfaReferenceBot` on
                `vortex, mondrian, race_track, marsh` @ `48k`)
              * Endurance Diagnostics (`BRF dV`, `BRF_42`, `GZ`, `mirror_avg_round`)
            and promote the winner to `checkpoints_s22_long4/main_s22_long4.pt`.
  - Step 3: Full 200g 48k Frozen Breaker Gauntlet (all 6 breakers + `long4_endurance`),
            Direct H2H vs `{s21_long4, s20, s19}` @ `48k` (R1 + Long-4 Forks), and
            full `TRAIN_R14` / `OOD25` bot check across all 12 `long_endurance` maps
            (exporting `eval_multimap_s22_long4.json` for Portfolio v3 ingestion).
  - Optional (`--run-redteam`, default `False`): Standalone `500u` `mode=0`
            `redteam_long4_endurance @ 48k` (skipped by default because Portfolio v3
            runs the full `500u` `mode=0` red-team directly after).
  - Step 4: Write `logs/s22_long4_polish/summary.json` (100% schema-compatible with
            `run_portfolio_v2_certification.py:load_candidate_telemetry`) +
            `docs/s22_long4_polish_report.md`, and prune intermediate checkpoints.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

os.environ.setdefault("RAYON_NUM_THREADS", str(max(1, (os.cpu_count() or 12) - 1)))

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl.map_partitions import (
    HELD_OUT_ALL_SET,
    OOD25,
    TRAIN_R14_SET,
    assert_zero_leakage,
    resolve_map_paths,
)
from rl.train_v5 import (
    ForkStageScheduler,
    load_and_validate_pfsp_init_weights,
    parse_args as parse_train_v5_args,
)
from scripts.run_phase2_search_v5 import (
    FIVE_MAP_ARCHIVE_REL,
    LONG4_ARCHIVE_REL,
    _c_free_gb,
    _link_or_copy,
    _parse_train_curve,
    _run_cmd,
    _utc_now,
    _write_json_atomic,
    run_h2h_worker,
)
from scripts.run_s21_long4_specialist import (
    BRIDGE_ARCHIVE_REL,
    FORBIDDEN_OOD_LONG_SLUGS,
    READY_ARCHIVE_REL,
    REDTEAM_TARGET_WR_PCT,
    RUSHER_FORBIDDEN_TOKENS,
    S15_MAIN_REL,
    S16_MAIN_REL,
    S19_MAIN_REL,
    S20_MAIN_REL,
    build_redteam_long4_48k_cmd,
    parse_s21_training_telemetry,
    run_s21_endurance_worker,
)

PY_EXE = sys.executable

DEFAULT_UPDATES = 350
DEFAULT_SEED = 225001
DEFAULT_REDTEAM_UPDATES = 500
DEFAULT_SELECT_ITERATES: Tuple[int, ...] = (250, 300, 350)

# 100% Long-4 Training Maps (ALL strictly in TRAIN_R14; ZERO OOD25 leakage!)
S22_LONG4_TRAIN_SLUGS: Tuple[str, ...] = ("mondrian", "vortex", "race_track", "marsh")

# Full 12-map `long_endurance` geometric route (sent_rbs >= 21.8 AND ai_rbs >= 19.0)
LONG_ENDURANCE_12_SLUGS: Tuple[str, ...] = (
    "battle_park",
    "battle_river",
    "bloon_circles",
    "bloonarius",
    "concrete_alley",
    "in_ruins",
    "marsh",
    "mondrian",
    "race_track",
    "roadblock",
    "treasure_hunt",
    "vortex",
)
OOD25_SET: Set[str] = set(OOD25)
LONG_ENDURANCE_TRAIN_R14_SLUGS: Tuple[str, ...] = tuple(
    s for s in LONG_ENDURANCE_12_SLUGS if s in TRAIN_R14_SET
)
LONG_ENDURANCE_OOD25_SLUGS: Tuple[str, ...] = tuple(
    s for s in LONG_ENDURANCE_12_SLUGS if s in OOD25_SET
)

# Warm-start checkpoint
S21_LONG4_MAIN_REL = "checkpoints_s21_long4/main_s21_long4.pt"

# Persistent fork curriculum targets (NO zero-floor collapse!)
READY_FORK_FLOOR_PROB = 0.10
BRIDGE_FORK_START_PROB = 0.15
BRIDGE_FORK_END_PROB = 0.05
FORK_NUM_STAGES = 5

# PFSP cap & hyperparameters
SINGLE_CAP_L4 = 0.28
SINGLE_CAP_MM = 0.28

# Sparring pool: (pool_member_name, group, target_weight, required, candidate_relative_paths)
# Total target weight = 0.76 (6 breakers) + 0.24 (4 champions) = 1.00; dynamically normalized if any optional path differs.
POOL_S22_SPECS: Tuple[Tuple[str, str, float, bool, Tuple[str, ...]], ...] = (
    # --- 6 Long-4 Endurance Breakers (76% prior) ---
    (
        "rt_v2_long4_endurance",
        "breaker",
        0.18,
        True,
        ("checkpoints_portfolio_v2/rt_v2_long4_endurance/best.pt",),
    ),
    (
        "redteam_long4_endurance_s21",
        "breaker",
        0.18,
        True,
        (
            "checkpoints_s21_long4/redteam_long4_endurance/best.pt",
            "checkpoints_s21_long4/redteam_long4_endurance_s21/best.pt",
            "checkpoints_portfolio_v2/pool_66/redteam_long4_endurance_s21.pt",
        ),
    ),
    (
        "redteam_long4_endurance_s20",
        "breaker",
        0.16,
        True,
        (
            "checkpoints_phase2_v8/redteam_long4_endurance/best.pt",
            "checkpoints_phase2_v8/redteam_long4_endurance_s20/best.pt",
            "checkpoints_portfolio_v2/pool_66/redteam_long4_endurance_s20.pt",
        ),
    ),
    (
        "redteam_long4_endurance_s19",
        "breaker",
        0.10,
        True,
        (
            "checkpoints_phase2_v7/redteam_long4_endurance/best.pt",
            "checkpoints_phase2_v7/redteam_long4_endurance_s19/best.pt",
            "checkpoints_portfolio_v2/pool_66/redteam_long4_endurance_s19.pt",
        ),
    ),
    (
        "redteam_long4_endurance_s18",
        "breaker",
        0.08,
        False,
        (
            "checkpoints_phase2_v6/redteam_long4_endurance/best.pt",
            "checkpoints_phase2_v6/redteam_long4_endurance_s18/best.pt",
            "checkpoints_portfolio_v2/pool_66/redteam_long4_endurance_s18.pt",
        ),
    ),
    (
        "redteam_long4_endurance_s17",
        "breaker",
        0.06,
        False,
        (
            "checkpoints_phase2_v5/redteam_long4_endurance/best.pt",
            "checkpoints_phase2_v5/redteam_long4_endurance_s17/best.pt",
            "checkpoints_portfolio_v2/pool_66/redteam_long4_endurance_s17.pt",
        ),
    ),
    # --- 4 Macro Champions (24% prior) ---
    (
        "main_s21_long4",
        "champion",
        0.08,
        True,
        (
            S21_LONG4_MAIN_REL,
            "checkpoints_portfolio_v2/pool_66/main_s21_long4_snap.pt",
        ),
    ),
    (
        "main_s19_search_v7",
        "champion",
        0.06,
        True,
        (
            S19_MAIN_REL,
            "checkpoints_portfolio_v2/pool_66/main_s19_search_v7_snap.pt",
        ),
    ),
    (
        "main_s20_search_v8",
        "champion",
        0.05,
        False,
        (
            S20_MAIN_REL,
            "checkpoints_portfolio_v2/pool_66/main_s20_search_v8_snap.pt",
        ),
    ),
    (
        "main_s16_search_v4",
        "champion",
        0.05,
        False,
        (
            S16_MAIN_REL,
            "checkpoints_portfolio_v2/pool_66/main_s16_search_v4_snap.pt",
        ),
    ),
)

# Optional 7th legacy breaker evaluated in Step 3 full frozen gauntlet so Portfolio v3 LP
# gets 100% cache coverage across ALL frozen Long-4 breakers!
LEGACY_LONG4_BREAKER_CANDIDATES: Tuple[str, ...] = (
    "checkpoints_portfolio_v2/pool_66/long4_endurance.pt",
    "checkpoints_portfolio_v1/pool_47/long4_endurance.pt",
    "checkpoints_s21_long4/pool_long4/long4_endurance.pt",
)


def _log(msg: str, log_file: Optional[Path] = None) -> None:
    line = f"[{_utc_now()}][S22Long4Polish] {msg}"
    print(line, flush=True)
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with open(log_file, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def _done_marker(log_root: Path, step_name: str) -> Path:
    return log_root / f".done_{step_name}.json"


def _mark_done(log_root: Path, step_name: str, payload: Mapping[str, Any]) -> None:
    _write_json_atomic(_done_marker(log_root, step_name), {"completed_utc": _utc_now(), **payload})


def _resolve_first_existing(rel_candidates: Sequence[str]) -> Optional[Path]:
    for rel in rel_candidates:
        p = REPO_ROOT / rel
        if p.is_file():
            return p
    return None


def _normalize_weights(
    pool_names: Sequence[str],
    raw_weights: Mapping[str, float],
    *,
    label: str,
) -> Dict[str, float]:
    missing = [k for k in raw_weights if k not in pool_names]
    if missing:
        raise ValueError(f"Weight keys for {label} not in pool_s22_long4: {missing}")
    bad = [k for k, v in raw_weights.items() if float(v) < 0.0]
    if bad:
        raise ValueError(f"Negative weight keys for {label}: {bad}")
    tot = sum(float(raw_weights.get(nm, 0.0)) for nm in pool_names)
    if tot <= 0.0:
        raise ValueError(f"Total weight sum for {label} must be > 0")
    out: Dict[str, float] = {}
    for nm in pool_names:
        v = float(raw_weights.get(nm, 0.0))
        out[nm] = round(v / tot, 8) if v > 0.0 else 0.0
    drift = round(1.0 - sum(out.values()), 8)
    if abs(drift) > 0.0:
        top_k = max(pool_names, key=lambda k: out[k])
        out[top_k] = round(out[top_k] + drift, 8)
    return out


def validate_s22_map_pool(maps_dir: str = "data/maps") -> Tuple[List[str], Dict[str, Any]]:
    """Build & strictly validate the 100% Long-4 Zero-Leakage training map pool."""
    slot_paths = resolve_map_paths(S22_LONG4_TRAIN_SLUGS, maps_dir=maps_dir)
    leak_audit = assert_zero_leakage(slot_paths, allow_held_out=False)

    unique_slugs = list(dict.fromkeys(S22_LONG4_TRAIN_SLUGS))
    if len(slot_paths) != 4 or len(unique_slugs) != 4:
        raise RuntimeError(f"Expected 4 Long-4 map slots, got {len(slot_paths)} ({unique_slugs})")
    forbidden_hit = [s for s in unique_slugs if s in FORBIDDEN_OOD_LONG_SLUGS or s in HELD_OUT_ALL_SET]
    if forbidden_hit:
        raise ValueError(f"Forbidden held-out/OOD map(s) found in S22 training pool: {forbidden_hit}")
    non_train_r14 = [s for s in unique_slugs if s not in TRAIN_R14_SET]
    if non_train_r14:
        raise ValueError(f"Map(s) outside TRAIN_R14 found in S22 training pool: {non_train_r14}")
    if "offside" in unique_slugs:
        raise ValueError("S22 Long-4 polish training pool must NOT include offside.")

    return slot_paths, leak_audit


def build_persistent_fork_stages_payload(
    *,
    updates: int,
    ready_floor: float = READY_FORK_FLOOR_PROB,
    bridge_start: float = BRIDGE_FORK_START_PROB,
    bridge_end: float = BRIDGE_FORK_END_PROB,
    num_stages: int = FORK_NUM_STAGES,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Build the persistent-floor multi-stage `ForkStageScheduler` payload (NO zero-floor collapse!):
      - `brf_gz_ready` held at ~`10%` floor throughout `u0..updates` (ending at exact `10.0%`!)
      - `r12_24_bridge` linearly annealed `15% -> 5%` (ending at exact `5.0%`!)
      - Total fork probability linearly anneals `25% -> 15%` (`75% -> 85%` pure R1).

    Verified against `rl.train_v5.ForkStageScheduler`:
      - Top-level key: `stages`
      - Per-stage keys: `name`, `start_upd`, `end_upd`, `schedule`, `prob_start`, `prob_end`,
        `archives: [{"path": ..., "weight": ...}, ...]`
    """
    bridge_p = REPO_ROOT / BRIDGE_ARCHIVE_REL
    ready_p = REPO_ROOT / READY_ARCHIVE_REL
    if not ready_p.is_file():
        raise FileNotFoundError(f"Required brf_gz_ready fork archive missing: {ready_p}")
    if not bridge_p.is_file():
        raise FileNotFoundError(f"Required r12_24_bridge fork archive missing: {bridge_p}")

    u_tot = max(1, int(updates))
    n_st = max(1, min(int(num_stages), u_tot))
    p_tot_start = float(ready_floor + bridge_start)
    p_tot_end = float(ready_floor + bridge_end)

    boundaries = [int(round(i * u_tot / n_st)) for i in range(n_st + 1)]
    boundaries[0] = 0
    boundaries[-1] = u_tot

    stages: List[Dict[str, Any]] = []
    stage_summary: List[Dict[str, Any]] = []
    for i in range(n_st):
        st_u = boundaries[i]
        en_u = boundaries[i + 1]
        f0 = st_u / float(u_tot)
        f1 = en_u / float(u_tot)
        p0 = p_tot_start + (p_tot_end - p_tot_start) * f0
        p1 = p_tot_start + (p_tot_end - p_tot_start) * f1
        if i == n_st - 1:
            # Pin final stage ratio to exact terminal target (ready=10.0%, bridge=5.0% at u_tot)
            w_ready = ready_floor / max(p_tot_end, 1e-9)
        else:
            p_mid = 0.5 * (p0 + p1)
            w_ready = ready_floor / max(p_mid, 1e-9)
        w_ready = max(0.0, min(1.0, round(w_ready, 6)))
        w_bridge = round(1.0 - w_ready, 6)

        stages.append({
            "name": f"stage{i}_u{st_u}_to_u{en_u}_persistent_ready10_bridge_anneal",
            "start_upd": st_u,
            "end_upd": en_u,
            "schedule": "linear",
            "prob_start": round(p0, 6),
            "prob_end": round(p1, 6),
            "archives": [
                {"path": READY_ARCHIVE_REL, "weight": w_ready},
                {"path": BRIDGE_ARCHIVE_REL, "weight": w_bridge},
            ],
        })
        stage_summary.append({
            "stage": i,
            "upd_range": [st_u, en_u],
            "total_fork_prob": [round(p0, 4), round(p1, 4)],
            "pure_r1_prob": [round(1.0 - p0, 4), round(1.0 - p1, 4)],
            "ready_effective_prob": [round(p0 * w_ready, 4), round(p1 * w_ready, 4)],
            "bridge_effective_prob": [round(p0 * w_bridge, 4), round(p1 * w_bridge, 4)],
        })

    payload: Dict[str, Any] = {
        "schema": "v5_fork_stages_v1",
        "created_utc": _utc_now(),
        "description": (
            f"S22 Long-4 Polish persistent-floor fork schedule ({u_tot}u @ 48k, {n_st} stages): "
            f"persistent {100.0 * ready_floor:.1f}% brf_gz_ready floor + "
            f"{100.0 * bridge_start:.1f}%->{100.0 * bridge_end:.1f}% r12_24_bridge "
            f"(total fork {100.0 * p_tot_start:.1f}%->{100.0 * p_tot_end:.1f}%, "
            f"pure R1 {100.0 * (1.0 - p_tot_start):.1f}%->{100.0 * (1.0 - p_tot_end):.1f}%)."
        ),
        "ready_archive": READY_ARCHIVE_REL,
        "bridge_archive": BRIDGE_ARCHIVE_REL,
        "ready_floor_target": ready_floor,
        "bridge_start_target": bridge_start,
        "bridge_end_target": bridge_end,
        "stages": stages,
    }
    meta = {
        "ready_archive": READY_ARCHIVE_REL,
        "bridge_archive": BRIDGE_ARCHIVE_REL,
        "num_stages": n_st,
        "total_fork_prob_start": round(p_tot_start, 4),
        "total_fork_prob_end": round(p_tot_end, 4),
        "pure_r1_prob_start": round(1.0 - p_tot_start, 4),
        "pure_r1_prob_end": round(1.0 - p_tot_end, 4),
        "stage_summary": stage_summary,
    }
    return payload, meta


def resolve_select_iterates(updates: int, raw_csv: str) -> Tuple[int, ...]:
    u_tot = int(updates)
    if raw_csv.strip():
        vals = sorted({int(x.strip()) for x in raw_csv.split(",") if x.strip()})
    else:
        vals = [u for u in DEFAULT_SELECT_ITERATES if u <= u_tot]
        if u_tot not in vals:
            vals.append(u_tot)
    vals = sorted({u for u in vals if 1 <= u <= u_tot})
    if not vals:
        vals = [u_tot]
    return tuple(vals)


# =============================================================================
# STEP 0: Disk Check, 100% Long-4 Zero-Leakage Maps, pool_s22_long4 & Forks
# =============================================================================

def setup_step0(
    *,
    ckpt_root: Path,
    log_root: Path,
    campaign_log: Path,
    updates: int,
    redteam_updates: int,
    data_dir: str = "data",
) -> Dict[str, Any]:
    free_gb = _c_free_gb()
    slot_paths, leak_audit = validate_s22_map_pool(maps_dir=str(Path(data_dir) / "maps"))
    if len(leak_audit["offending_slugs"]) != 0:
        raise RuntimeError(f"Zero-leakage check failed: {leak_audit}")

    # Assemble dedicated Zero-Rusher pool_s22_long4 (6 breakers + 4 champions)
    pool_entries: Dict[str, Path] = {}
    raw_weights: Dict[str, float] = {}
    breaker_names: List[str] = []
    champion_names: List[str] = []
    skipped_optional: List[str] = []

    for nm, grp, w_raw, required, rel_cands in POOL_S22_SPECS:
        src = _resolve_first_existing(rel_cands)
        if src is None:
            if required:
                raise FileNotFoundError(
                    f"Required pool_s22_long4 opponent `{nm}` missing. Tried: {list(rel_cands)}"
                )
            skipped_optional.append(nm)
            continue
        pool_entries[nm] = src
        raw_weights[nm] = float(w_raw)
        if grp == "breaker":
            breaker_names.append(nm)
        else:
            champion_names.append(nm)

    pool_names = sorted(pool_entries.keys())
    breaker_names_sorted = sorted(breaker_names)
    champion_names_sorted = sorted(champion_names)

    # Strict Zero-Rusher invariant
    rusher_hits = [nm for nm in pool_names if any(tok in nm.lower() for tok in RUSHER_FORBIDDEN_TOKENS)]
    if rusher_hits:
        raise RuntimeError(f"Zero-Rusher pool_s22_long4 violation: forbidden opponent(s) {rusher_hits}")

    # Hardlink pool into checkpoints_s22_long4/pool_s22_long4/
    pool_dir = ckpt_root / "pool_s22_long4"
    pool_dir.mkdir(parents=True, exist_ok=True)
    wanted_files = {f"{nm}.pt" for nm in pool_names}
    for old in pool_dir.glob("*.pt"):
        if old.name not in wanted_files:
            old.unlink()
    for nm, src in sorted(pool_entries.items()):
        _link_or_copy(src, pool_dir / f"{nm}.pt")

    actual_files = sorted(p.stem for p in pool_dir.glob("*.pt"))
    if actual_files != pool_names:
        raise RuntimeError(f"pool_s22_long4 mismatch on disk: expected {pool_names}, got {actual_files}")

    # Dynamically normalized weights (exact 0.76 breakers / 0.24 champions when all 10 exist)
    weights_l4 = _normalize_weights(pool_names, raw_weights, label="L4")
    l4_breaker_mass_pct = round(100.0 * sum(weights_l4[nm] for nm in breaker_names_sorted), 4)
    l4_champion_mass_pct = round(100.0 * sum(weights_l4[nm] for nm in champion_names_sorted), 4)

    pfsp_payload: Dict[str, Any] = {
        "schema": "v5_pfsp_init_weights_v2_regime_scoped",
        "created_utc": _utc_now(),
        "description": (
            "S22 Long-4 Polish zero-rusher regime-scoped PFSP priors "
            "(8/8 L4 slots @ cap=0.28 across 6 Long-4 endurance breakers [76%] + "
            "4 macro champions [24%], 0 Offside slots, 0.0 Offside rushers)."
        ),
        "regime_scoped": True,
        "single_cap_l4": SINGLE_CAP_L4,
        "single_cap_mm": SINGLE_CAP_MM,
        "pool_count": len(pool_names),
        "active_counts": {
            "off": 0,
            "l4": sum(1 for v in weights_l4.values() if v > 0.0),
            "mm": sum(1 for v in weights_l4.values() if v > 0.0),
        },
        "pool_names": pool_names,
        "weights": dict(weights_l4),
        "weights_l4": dict(weights_l4),
        "weights_mm": dict(weights_l4),
    }

    # Strict validation via rl.train_v5.load_and_validate_pfsp_init_weights
    validated_pfsp = load_and_validate_pfsp_init_weights(
        pfsp_payload,
        league_names=pool_names,
        default_single_cap=SINGLE_CAP_L4,
        default_regime_scoped=True,
        allow_unknown_keys=False,
        pfsp_mode="nash_adapt",
    )
    if not validated_pfsp["regime_scoped"]:
        raise RuntimeError("Validated PFSP payload must have regime_scoped=True.")
    if abs(float(validated_pfsp["single_cap_l4"]) - SINGLE_CAP_L4) > 1e-9:
        raise RuntimeError(f"Unexpected validated single_cap_l4: {validated_pfsp['single_cap_l4']}")

    pfsp_init_path = log_root / "pfsp_init_weights_s22_long4.json"
    _write_json_atomic(pfsp_init_path, pfsp_payload)

    # Persistent-Floor Multi-Stage Fork Schedule (NO zero-floor collapse!)
    fork_payload, fork_meta = build_persistent_fork_stages_payload(updates=updates)
    fork_stages_path = log_root / "fork_stages_s22_long4.json"
    _write_json_atomic(fork_stages_path, fork_payload)
    sched = ForkStageScheduler.from_json(fork_stages_path)
    if len(sched.stages) != fork_meta["num_stages"]:
        raise RuntimeError(f"Expected {fork_meta['num_stages']} fork stages, got {len(sched.stages)}")

    probe_u0 = sched.resolve(0)
    probe_mid = sched.resolve(max(0, updates // 2))
    probe_last = sched.resolve(max(0, updates - 1))
    probe_end = sched.resolve(int(updates))
    if float(probe_end["fork_prob"]) < READY_FORK_FLOOR_PROB:
        raise RuntimeError(
            f"Fork floor violation: terminal fork_prob={probe_end['fork_prob']} < {READY_FORK_FLOOR_PROB}"
        )
    fork_meta["resolved_probes"] = {
        "u0_prob": round(float(probe_u0["fork_prob"]), 4),
        "u_mid_prob": round(float(probe_mid["fork_prob"]), 4),
        "u_last_prob": round(float(probe_last["fork_prob"]), 4),
        "u_end_prob": round(float(probe_end["fork_prob"]), 4),
    }

    # Optional standalone Red-Team fork schedule (only executed if --run-redteam is passed)
    rt_fork_path = log_root / "fork_stages_redteam_long4_48k.json"
    rt_mid = min(250, int(redteam_updates))
    rt_fork_payload = {
        "schema": "v5_fork_stages_v1",
        "created_utc": _utc_now(),
        "description": (
            f"Optional mode=0 Red-Team Long-4 endurance @ 48k ({redteam_updates}u): "
            f"anneal 0.20 -> 0.0 over u0..{rt_mid}, then 0.0 pure R1 over u{rt_mid}..{redteam_updates}."
        ),
        "stages": [
            {
                "name": "rt_long4_anneal_20_to_0",
                "start_upd": 0,
                "end_upd": rt_mid,
                "schedule": "linear",
                "prob_start": 0.20,
                "prob_end": 0.00,
                "archives": [{"path": FIVE_MAP_ARCHIVE_REL, "weight": 1.0}],
            },
            {
                "name": "rt_long4_pure_r1_tail",
                "start_upd": rt_mid,
                "end_upd": int(redteam_updates),
                "schedule": "linear",
                "prob_start": 0.00,
                "prob_end": 0.00,
                "archives": [],
            },
        ],
    }
    _write_json_atomic(rt_fork_path, rt_fork_payload)
    ForkStageScheduler.from_json(rt_fork_path)

    # Resolved source paths for auditability
    pool_sources = {nm: str(src) for nm, src in sorted(pool_entries.items())}
    legacy_l4_src = _resolve_first_existing(LEGACY_LONG4_BREAKER_CANDIDATES)

    _log(
        f"Step 0 ready | C: free={free_gb:.2f} GB | maps={len(slot_paths)} (100% Long-4: "
        f"{list(S22_LONG4_TRAIN_SLUGS)}, ood25_leak=0) | pool_s22_long4={len(pool_names)} "
        f"(breakers={len(breaker_names_sorted)} [{l4_breaker_mass_pct:.1f}%], "
        f"champions={len(champion_names_sorted)} [{l4_champion_mass_pct:.1f}%], 0% rushers) | "
        f"forks: {fork_meta['total_fork_prob_start']:.2f}->{fork_meta['total_fork_prob_end']:.2f} "
        f"(persistent ready=0.10 + bridge 0.15->0.05; pure R1 75%->85%)",
        campaign_log,
    )

    return {
        "c_free_gb_start": free_gb,
        "slot_paths": slot_paths,
        "leak_audit": leak_audit,
        "pool_dir": str(pool_dir),
        "pool_names": pool_names,
        "pool_sources": pool_sources,
        "breaker_names": breaker_names_sorted,
        "champion_names": champion_names_sorted,
        "skipped_optional": skipped_optional,
        "legacy_long4_breaker": (str(legacy_l4_src) if legacy_l4_src is not None else ""),
        "pfsp_init_path": str(pfsp_init_path),
        "fork_stages_path": str(fork_stages_path),
        "rt_fork_path": str(rt_fork_path),
        "weights_l4": weights_l4,
        "l4_breaker_mass_pct": l4_breaker_mass_pct,
        "l4_champion_mass_pct": l4_champion_mass_pct,
        "fork_meta": fork_meta,
    }


# =============================================================================
# STEP 1: TRAIN COMMAND BUILDER (350u @ 48k, H=240, mode=35, Pure RL)
# =============================================================================

def build_train_s22_long4_cmd(
    *,
    slot_paths: Sequence[str],
    init_ckpt: Path,
    pool_dir: Path,
    pfsp_init_path: Path,
    fork_stages_path: Path,
    save_dir: Path,
    log_file: Path,
    updates: int = DEFAULT_UPDATES,
    seed: int = DEFAULT_SEED,
    data_dir: str = "data",
) -> List[str]:
    return [
        PY_EXE, "-m", "rl.train_v5",
        "--data-dir", data_dir,
        "--map-paths", *list(slot_paths),
        "--init-ckpt", str(init_ckpt),
        "--tower-encoder-mode", "decoupled_v1",
        "--decoupled-ptr-query",
        "--legal-target-cond",
        "--map-summary-dim", "48",
        # Pure RL invariants (forbid_subbrf_farm_p2 = False, NO surgical resets!)
        "--sim2real",
        "--shaping", "0.0",
        "--kl-anchor-coef", "0.0",
        "--wait1-only",
        "--disable-reserve",
        "--no-dual-selfplay",
        "--v4-league-frac", "0",
        "--allow-hash-mismatch",
        # Mode 35 native bot anchor (81.25% ext neural + 18.75% GM/DfaRef/PF/R13P/Meta)
        # 350u @ 48k max_ticks, save every 50u -> ckpt_u{250,300,350}.pt
        "--mode", "35",
        "--num-envs", "256",
        "--rollout-steps", "256",
        "--ppo-epochs", "2",
        "--minibatches", "8",
        "--updates", str(int(updates)),
        "--save-every", "50",
        "--max-ticks", "48000",
        "--seed", str(int(seed)),
        "--lr", "3.5e-5",
        "--lr-end", "8.0e-6",
        "--critic-lr", "1.5e-4",
        "--critic-warmup-updates", "5",
        "--ent-coef", "0.0018",
        "--ent-coef-end", "0.00035",
        "--sub-ent-mult", "0.08",
        "--actor-adam-eps", "1e-7",
        "--clip-coef", "0.15",
        "--target-kl", "0.02",
        "--gamma", "1.0",
        "--gae-lambda", "0.997",
        # Persistent-Floor Fork Curriculum (10% ready floor + 15%->5% bridge = 75%->85% R1)
        "--fork-stages-json", str(fork_stages_path),
        "--fork-match-map",
        "--fork-burnin", "4",
        # Zero-Rusher Regime-Scoped PFSP (8/8 Long-4 slots across 6 breakers + 4 champions)
        "--league-dir", str(pool_dir),
        "--league-frac", "0.8462",
        "--pfsp-regime-scoped",
        "--pfsp-mode", "nash_adapt",
        "--pfsp-k-sim", "8",
        "--pfsp-offside-slots", "0",
        "--pfsp-long4-slots", "8",
        "--pfsp-switch-every", "1",
        "--pfsp-nash-min-explore", "20",
        "--pfsp-nash-min-floor", "0.015",
        "--pfsp-nash-single-cap", str(SINGLE_CAP_L4),
        "--pfsp-continuous-severity",
        "--pfsp-init-weights-json", str(pfsp_init_path),
        # Deep Search H=240 (8 SP + 16 Long-4 PFSP roots, max_per_map=6 across 4 maps = 24 cap)
        "--search-every", "12",
        "--search-roots", "8",
        "--search-pfsp-roots", "16",
        "--search-pfsp-offside-roots", "0",
        "--search-pfsp-long4-roots", "16",
        "--search-max-per-map", "6",
        "--search-k", "8",
        "--search-r", "8",
        "--search-h", "240",
        "--search-c-scale", "0.80",
        "--search-ptr-c-scale", "1.20",
        "--search-ptr-kl-weight", "1.4",
        "--search-distill-actor-lr", "1.5e-4",
        "--search-distill-critic-lr", "2.0e-4",
        "--search-distill-steps", "3",
        "--search-probe-ptr",
        "--force-macro-probe",
        "--save-dir", str(save_dir),
        "--run-name", "s22_long4_polish",
        "--log-file", str(log_file),
    ]


# =============================================================================
# CHUNKED H2H + ISOLATED LONG-ENDURANCE BOT WORKER
# =============================================================================

def run_h2h_chunked(
    pairs: Sequence[Dict[str, Any]],
    *,
    work_dir: Path,
    tag: str,
    fork_h2h_pairs: Sequence[Dict[str, Any]] = (),
    chunk_size: int = 12,
    data_dir: str = "data",
    log_file: Optional[Path] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    work_dir.mkdir(parents=True, exist_ok=True)
    merged: Dict[str, Any] = {}
    merged_forks: Dict[str, Any] = {}
    pairs_list = list(pairs)
    fork_list = list(fork_h2h_pairs)
    n_chunks = max(1, (len(pairs_list) + chunk_size - 1) // chunk_size) if pairs_list else 1
    for c_i in range(n_chunks):
        chunk_p = pairs_list[c_i * chunk_size : (c_i + 1) * chunk_size]
        chunk_f = fork_list if c_i == n_chunks - 1 else []
        if not chunk_p and not chunk_f:
            continue
        job_p = work_dir / f"h2h_{tag}_c{c_i}.json"
        out_p = work_dir / f"h2h_{tag}_c{c_i}_out.json"
        _write_json_atomic(
            job_p,
            {"data_dir": data_dir, "out_json": str(out_p), "pairs": chunk_p, "fork_h2h_pairs": chunk_f},
        )
        _run_cmd(
            [PY_EXE, str(Path(__file__).resolve()), "--h2h-worker-json", str(job_p)],
            log_path=log_file,
            label=f"h2h:{tag}:c{c_i}",
        )
        data = json.loads(out_p.read_text(encoding="utf-8"))
        merged.update(data.get("results") or {})
        merged_forks.update(data.get("fork_h2h_results") or {})
    return merged, merged_forks


def run_long_endurance_bot_worker(job_json_path: Path) -> int:
    """
    Isolated GPU/CPU worker for Long-4 (Step 2) and full 12-map `long_endurance` (Step 3)
    bot checks against `Grandmaster` (mode=21), `ProFarm` (mode=5), and `DfaReferenceBot`
    (mode=26) at `max_ticks=48000` (50g per map per bot).

    Reports BOTH:
      - `combined` (`Grandmaster + ProFarm + DfaReferenceBot`, 3-bot)
      - `combined_gm_pf` (`Grandmaster + ProFarm`, 2-bot exact match to `eval_r14_multimap_suite.py`)
    and optionally writes `eval_multimap_s22_long4.json` compatible with Portfolio v2/v3's
    `load_candidate_telemetry`.
    """
    import btdb_env
    import torch
    from rl.cand_map_summary import build_cand_map_summary
    from rl.train_v5 import (
        V5_NUM_PTR_TYPES,
        V5_NUM_TYPES,
        V5_OBS_DIM,
        V5_ORACLE_K_DEFAULT,
        _make_bit_masks_24,
        _make_bit_masks_64,
        act_v5_batch,
        apply_sim2real_obs_mask,
        build_sim2real_obs_mask,
        load_v5_model,
    )
    from scripts.eval_v5_scoreboard import wilson_ci

    spec = json.loads(job_json_path.read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    data_dir = str(spec.get("data_dir", "data"))
    ckpt_path = str(spec["ckpt"])
    label_tag = str(spec.get("label", Path(ckpt_path).stem))
    map_slugs: List[str] = list(spec["map_slugs"])
    games_per_map = int(spec.get("games_per_map", 50))
    max_ticks = int(spec.get("max_ticks", 48000))
    base_seed = int(spec.get("seed", DEFAULT_SEED + 310))
    out_json = Path(spec["out_json"])
    multimap_out_json = Path(spec["multimap_out_json"]) if spec.get("multimap_out_json") else None
    log_file = Path(spec["log_file"]) if spec.get("log_file") else None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    model, _ = load_v5_model(ckpt_path, device, allow_hash_mismatch=True)
    model = model.to(device=device, dtype=torch.float32).eval()
    bm64 = _make_bit_masks_64(device)
    bm24 = _make_bit_masks_24(device)
    s2r_mask = build_sim2real_obs_mask(V5_OBS_DIM, device, torch.float32)

    bot_specs: Tuple[Tuple[str, int], ...] = (
        ("Grandmaster", 21),
        ("ProFarm", 5),
        ("DfaReferenceBot", 26),
    )
    map_paths = resolve_map_paths(map_slugs, maps_dir=str(Path(data_dir) / "maps"))
    per_map: Dict[str, Any] = {}

    with torch.no_grad():
        for m_i, (slug, mp) in enumerate(zip(map_slugs, map_paths)):
            by_bot: Dict[str, Any] = {}
            tot_w, tot_d, tot_l = 0, 0, 0
            gm_pf_w, gm_pf_d, gm_pf_l = 0, 0, 0
            all_rnds: List[int] = []
            gm_pf_rnds: List[int] = []
            for b_i, (b_name, b_mode) in enumerate(bot_specs):
                B = games_per_map
                env = btdb_env.VecOffsideEnv(
                    data_dir, B, 6, max_ticks, b_mode, 0.0, False, [mp], 0, True, False,
                    base_seed + m_i * 100 + b_i * 17,
                )
                env.set_disable_reserve(True)
                env.set_wait1_only(True)
                cf_np, cxy_np = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
                cf_g = torch.from_numpy(cf_np).to(device=device, dtype=torch.float32)
                cxy_g = torch.from_numpy(cxy_np).to(device=device, dtype=torch.float32)
                ms_g = build_cand_map_summary(cf_g).to(device=device, dtype=torch.float32)
                ok_g = model.encode_oracle_static_keys(cf_g)

                obs_u16 = np.empty((B, V5_OBS_DIM), dtype=np.uint16)
                tm_np = np.empty((B, V5_NUM_TYPES), dtype=np.bool_)
                pm_np = np.empty((B, V5_NUM_PTR_TYPES), dtype=np.uint32)
                pb_np = np.empty((B, 3, 2), dtype=np.uint64)
                mids = np.zeros((B,), dtype=np.int64)
                rew = np.empty((B,), dtype=np.float32)
                done = np.empty((B,), dtype=np.float32)
                rnd = np.empty((B,), dtype=np.int32)
                win = np.empty((B,), dtype=np.int32)
                aw, dt = np.ones((B,), np.uint8), np.ones((B,), np.uint8)
                z_a2 = np.zeros((B,), dtype=np.int64)

                env.reset_v5_into_bf16(
                    obs_u16, tm_np, pm_np, place_mode="oracle_ptr", cand_bits_p0=pb_np, map_ids=mids,
                )
                h_l = model.init_hidden(B, device, dtype=torch.float32)
                finished = np.zeros((B,), dtype=np.bool_)
                w_b, d_b_cnt, l_b = 0, 0, 0
                r_b: List[int] = []

                for _ in range(max_ticks // 6 + 32):
                    if finished.all():
                        break
                    obs_f = (obs_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
                    obs_act = apply_sim2real_obs_mask(
                        torch.from_numpy(obs_f).to(device=device, dtype=torch.float32), s2r_mask
                    )
                    tm_g = torch.from_numpy(tm_np).to(device=device)
                    tm_g[:, 1:3] = False
                    tm_g[:, 18:24] = False
                    pm_g = torch.from_numpy(pm_np.view(np.int32)).to(device=device)
                    pb_g = torch.from_numpy(pb_np.view(np.int64)).to(device=device)
                    mi_g = torch.from_numpy(mids).to(device=device)
                    out_a = act_v5_batch(
                        model=model, env=env, player_idx=0, env_indices_np=None,
                        obs_actor_gpu=obs_act, obs_priv_gpu=None, tmask_gpu=tm_g, pmask_gpu=pm_g,
                        place_bits_gpu=pb_g, map_ids_gpu=mi_g, awake_mask_gpu=None, awake_mask_cpu=None,
                        h=h_l, hc=None, bit_masks_64=bm64, bit_masks_24=bm24, bit_masks_16=None,
                        oracle_static_keys=ok_g, oracle_cand_xy=cxy_g, static_map_grid=None,
                        z_gpu=None, greedy=False, compute_logp=False, amp_dtype=torch.float32,
                        map_summaries=ms_g,
                    )
                    h_l = out_a["h"]
                    env.step_v5_into_bf16(
                        out_a["at_np"], out_a["arg1_np"], z_a2, None, None, None,
                        obs_u16, tm_np, pm_np, rew, done, rnd, win, aw, dt,
                        place_mode="oracle_ptr", cand_bits_p0=pb_np, map_ids=mids,
                    )
                    d_mask = done > 0.5
                    if d_mask.any():
                        jd = d_mask & (~finished)
                        for ei in np.flatnonzero(jd):
                            finished[ei] = True
                            r_b.append(int(rnd[ei]))
                            if win[ei] > 0:
                                w_b += 1
                            elif win[ei] < 0:
                                l_b += 1
                            else:
                                d_b_cnt += 1
                        h_l[:, torch.from_numpy(d_mask).to(device=device), :] = 0.0

                wr, lo, hi = wilson_ci(w_b + 0.5 * d_b_cnt, w_b + d_b_cnt + l_b)
                by_bot[b_name] = {
                    "bot_mode": b_mode,
                    "games": w_b + d_b_cnt + l_b,
                    "wdl": f"{w_b}-{d_b_cnt}-{l_b}",
                    "wr_pct": round(100.0 * wr, 2),
                    "wilson_ci95_pct": [round(100.0 * lo, 2), round(100.0 * hi, 2)],
                    "avg_round": round(float(np.mean(r_b)), 2) if r_b else 0.0,
                }
                tot_w += w_b
                tot_d += d_b_cnt
                tot_l += l_b
                all_rnds.extend(r_b)
                if b_name in ("Grandmaster", "ProFarm"):
                    gm_pf_w += w_b
                    gm_pf_d += d_b_cnt
                    gm_pf_l += l_b
                    gm_pf_rnds.extend(r_b)

            c3_wr, c3_lo, c3_hi = wilson_ci(tot_w + 0.5 * tot_d, tot_w + tot_d + tot_l)
            c2_wr, c2_lo, c2_hi = wilson_ci(gm_pf_w + 0.5 * gm_pf_d, gm_pf_w + gm_pf_d + gm_pf_l)
            if slug in S22_LONG4_TRAIN_SLUGS:
                split_tag = "train_r14_long4"
            elif slug in TRAIN_R14_SET:
                split_tag = "train_r14_long_proxy"
            elif slug in OOD25_SET:
                split_tag = "ood25_long_endurance"
            else:
                split_tag = "pool_reserve_long_endurance"

            per_map[slug] = {
                "split": split_tag,
                "by_bot": by_bot,
                "combined": {
                    "games": tot_w + tot_d + tot_l,
                    "wdl": f"{tot_w}-{tot_d}-{tot_l}",
                    "wr_pct": round(100.0 * c3_wr, 2),
                    "wilson_ci95_pct": [round(100.0 * c3_lo, 2), round(100.0 * c3_hi, 2)],
                    "avg_round": round(float(np.mean(all_rnds)), 2) if all_rnds else 0.0,
                },
                "combined_gm_pf": {
                    "games": gm_pf_w + gm_pf_d + gm_pf_l,
                    "wdl": f"{gm_pf_w}-{gm_pf_d}-{gm_pf_l}",
                    "wr_pct": round(100.0 * c2_wr, 2),
                    "wilson_ci95_pct": [round(100.0 * c2_lo, 2), round(100.0 * c2_hi, 2)],
                    "avg_round": round(float(np.mean(gm_pf_rnds)), 2) if gm_pf_rnds else 0.0,
                },
            }
            _log(
                f"[BotCheck48k][{label_tag}][{slug}] 3bot={per_map[slug]['combined']['wr_pct']:.2f}% "
                f"GM+PF={per_map[slug]['combined_gm_pf']['wr_pct']:.2f}% "
                f"(GM={by_bot['Grandmaster']['wr_pct']:.1f}%, PF={by_bot['ProFarm']['wr_pct']:.1f}%, "
                f"DfaRef={by_bot['DfaReferenceBot']['wr_pct']:.1f}%)",
                log_file,
            )

    def _agg_group(slugs_grp: Sequence[str], key: str = "combined") -> Dict[str, Any]:
        present = [(s, float(per_map[s][key]["wr_pct"])) for s in slugs_grp if s in per_map]
        if not present:
            return {"count": 0, "mean_wr": 0.0, "worst_map": "", "worst_wr": 0.0}
        w_s, w_v = min(present, key=lambda kv: kv[1])
        return {
            "count": len(present),
            "mean_wr": round(sum(v for _, v in present) / len(present), 2),
            "worst_map": w_s,
            "worst_wr": round(w_v, 2),
        }

    g_l4_3b = _agg_group(S22_LONG4_TRAIN_SLUGS, "combined")
    g_l4_2b = _agg_group(S22_LONG4_TRAIN_SLUGS, "combined_gm_pf")
    g_r14_3b = _agg_group(LONG_ENDURANCE_TRAIN_R14_SLUGS, "combined")
    g_r14_2b = _agg_group(LONG_ENDURANCE_TRAIN_R14_SLUGS, "combined_gm_pf")
    g_ood_3b = _agg_group(LONG_ENDURANCE_OOD25_SLUGS, "combined")
    g_ood_2b = _agg_group(LONG_ENDURANCE_OOD25_SLUGS, "combined_gm_pf")
    g_all_3b = _agg_group(map_slugs, "combined")
    g_all_2b = _agg_group(map_slugs, "combined_gm_pf")

    payload = {
        "schema": "s22_long_endurance_bot_check_v1",
        "timestamp_utc": _utc_now(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "label": label_tag,
        "ckpt": ckpt_path,
        "max_ticks": max_ticks,
        "games_per_map_per_bot": games_per_map,
        "train_r14_long4_mean_wr": g_l4_3b["mean_wr"],
        "train_r14_long4_worst_map": g_l4_3b["worst_map"],
        "train_r14_long4_worst_wr": g_l4_3b["worst_wr"],
        "train_r14_long4_gm_pf_mean_wr": g_l4_2b["mean_wr"],
        "train_r14_long7_mean_wr": g_r14_3b["mean_wr"],
        "train_r14_long7_worst_map": g_r14_3b["worst_map"],
        "train_r14_long7_worst_wr": g_r14_3b["worst_wr"],
        "train_r14_long7_gm_pf_mean_wr": g_r14_2b["mean_wr"],
        "ood25_long4_mean_wr": g_ood_3b["mean_wr"],
        "ood25_long4_worst_map": g_ood_3b["worst_map"],
        "ood25_long4_worst_wr": g_ood_3b["worst_wr"],
        "ood25_long4_gm_pf_mean_wr": g_ood_2b["mean_wr"],
        "long_endurance_all_mean_wr": g_all_3b["mean_wr"],
        "long_endurance_all_gm_pf_mean_wr": g_all_2b["mean_wr"],
        "per_map": per_map,
    }
    _write_json_atomic(out_json, payload)

    # Also export Portfolio v2/v3 `eval_multimap_*.json` compatible structure when requested!
    if multimap_out_json is not None:
        r14_pm = {
            s: {
                "combined": per_map[s]["combined_gm_pf"],
                "combined_3bot": per_map[s]["combined"],
                "by_bot": per_map[s]["by_bot"],
            }
            for s in LONG_ENDURANCE_TRAIN_R14_SLUGS
            if s in per_map
        }
        ood_pm = {
            s: {
                "combined": per_map[s]["combined_gm_pf"],
                "combined_3bot": per_map[s]["combined"],
                "by_bot": per_map[s]["by_bot"],
            }
            for s in LONG_ENDURANCE_OOD25_SLUGS
            if s in per_map
        }
        mm_payload = {
            "schema": "s22_long_endurance_multimap_compat_v1",
            "timestamp_utc": _utc_now(),
            "ckpt": ckpt_path,
            "max_ticks": max_ticks,
            "subjects": [
                {
                    "label": label_tag,
                    "ckpt": ckpt_path,
                    "suites": {
                        "train_r14": {
                            "mean_wr_pct": g_r14_2b["mean_wr"],
                            "per_map": r14_pm,
                        },
                        "ood25": {
                            "mean_wr_pct": g_ood_2b["mean_wr"],
                            "per_map": ood_pm,
                        },
                    },
                }
            ],
        }
        _write_json_atomic(multimap_out_json, mm_payload)

    return 0


# =============================================================================
# STEP 2: PRINCIPLED GATE-4 ITERATE SELECTION ACROSS {u250, u300, u350}
# =============================================================================

def extract_endurance_summary_metrics(ed_json: Mapping[str, Any]) -> Dict[str, float]:
    """Extract canonical Gate-4 endurance diagnostics (exact match to Portfolio v2/v3)."""
    m_p = ((ed_json.get("mirror_192g") or {}).get("pooled")) or {}
    mon = ((ed_json.get("ptr_and_critic_probe") or {}).get("mondrian_cash_ready_snaps")) or {}
    pp = mon.get("policy_probs") or {}
    cdv = mon.get("critic_dv") or {}
    brf_dv = float((((cdv.get("brf_30_to_40") or {}).get("dV_net") or {}).get("mean")) or 0.0)
    brf42_p = float(((pp.get("brf_4x_to_42") or {}).get("joint_p_pct")) or 0.0)
    gz_p = float(((pp.get("gz_03_to_04") or {}).get("joint_p_pct")) or 0.0)
    return {
        "brf_30_40_dv": round(brf_dv, 6),
        "brf_4x_42_joint_p_pct": round(brf42_p, 4),
        "gz_03_04_joint_p_pct": round(gz_p, 4),
        "mirror_avg_round": round(float(m_p.get("avg_round", 0.0)), 3),
        "mirror_pct_r35_plus": round(float(m_p.get("pct_r35_plus", 0.0)), 2),
        "mirror_pct_r40_plus": round(float(m_p.get("pct_r40_plus", 0.0)), 2),
        "mirror_pct_r45_plus": round(float(m_p.get("pct_r45_plus", 0.0)), 2),
        "mirror_peak_40_brf": round(float(m_p.get("peak_40_brf", 0.0)), 3),
        "mirror_peak_42_brf": round(float(m_p.get("peak_42_brf", 0.0)), 3),
        "mirror_peak_bia": round(float(m_p.get("peak_bia", 0.0)), 3),
        "mirror_gz_built_per_game": round(float(m_p.get("gz_built_per_game", 0.0)), 3),
    }


def select_best_iterate(candidates: Mapping[str, Mapping[str, Any]]) -> Tuple[str, Dict[str, Any]]:
    """
    Deterministic lexicographic iterate selector aligned with Portfolio v3's Gate-4 LP:
      1. Pass all 4 Gate-4 endurance guards (`BRF dV >= 0.005`, `BRF_42 >= 50%`,
         `GZ >= 15%`, `mirror_avg_round >= 35.0`)
      2. Pass Long-4 bot floor (`mean >= 97.0%`, `vortex >= 96.0%`, `mondrian >= 96.0%`)
      3. Prefer strong GZ & BRF_42 headroom (`GZ >= 20%` and `BRF_42 >= 60%`)
      4. Minimize worst attacker WR across the 6 frozen Long-4 endurance breakers @ 48k
      5. Minimize mean attacker WR across the 6 frozen Long-4 endurance breakers @ 48k
      6. Maximize Long-4 bot mean WR
      7. Maximize GZ joint_p %
    """
    ranked: List[Tuple[Tuple[Any, ...], str, Dict[str, Any]]] = []
    for tag, rec in candidates.items():
        ed = rec["endurance_metrics"]
        bots = rec["long4_bots"]
        brk = rec["frozen_6breaker_48k"]

        vortex_wr = float(((bots.get("per_map") or {}).get("vortex") or {}).get("combined", {}).get("wr_pct", 0.0))
        mondrian_wr = float(((bots.get("per_map") or {}).get("mondrian") or {}).get("combined", {}).get("wr_pct", 0.0))
        l4_bot_mean = float(bots.get("train_r14_long4_mean_wr", 0.0))

        gate4_pass = (
            float(ed["brf_30_40_dv"]) >= 0.005
            and float(ed["brf_4x_42_joint_p_pct"]) >= 50.0
            and float(ed["gz_03_04_joint_p_pct"]) >= 15.0
            and float(ed["mirror_avg_round"]) >= 35.0
        )
        bots_pass = (l4_bot_mean >= 97.0 and vortex_wr >= 96.0 and mondrian_wr >= 96.0)
        headroom_pass = (
            float(ed["gz_03_04_joint_p_pct"]) >= 20.0
            and float(ed["brf_4x_42_joint_p_pct"]) >= 60.0
        )
        worst_brk = float(brk["worst_48k_wr_pct"])
        mean_brk = float(brk["mean_48k_wr_pct"])

        score_tuple = (
            int(gate4_pass),
            int(bots_pass),
            int(headroom_pass),
            -round(worst_brk, 4),
            -round(mean_brk, 4),
            round(l4_bot_mean, 4),
            round(float(ed["gz_03_04_joint_p_pct"]), 4),
        )
        summary_row = {
            "iterate": tag,
            "gate4_pass": gate4_pass,
            "bots_pass": bots_pass,
            "headroom_pass": headroom_pass,
            "worst_6breaker_48k_wr_pct": worst_brk,
            "worst_6breaker_name": str(brk["worst_48k_breaker"]),
            "mean_6breaker_48k_wr_pct": mean_brk,
            "long4_bots_mean_wr": l4_bot_mean,
            "vortex_wr": vortex_wr,
            "mondrian_wr": mondrian_wr,
            "brf_30_40_dv": float(ed["brf_30_40_dv"]),
            "brf_4x_42_joint_p_pct": float(ed["brf_4x_42_joint_p_pct"]),
            "gz_03_04_joint_p_pct": float(ed["gz_03_04_joint_p_pct"]),
            "mirror_avg_round": float(ed["mirror_avg_round"]),
        }
        ranked.append((score_tuple, tag, summary_row))

    ranked.sort(key=lambda x: x[0], reverse=True)
    best_tag = ranked[0][1]
    return best_tag, {
        "selected_iterate": best_tag,
        "ranking": [r[2] for r in ranked],
    }


# =============================================================================
# STEP 4: SCORECARD & MARKDOWN REPORT GENERATOR
# =============================================================================

def evaluate_s22_scorecard(summary: Mapping[str, Any]) -> Dict[str, Any]:
    h2h = summary["direct_h2h"]
    frozen = summary["frozen_endurance_gauntlet"]
    bots = summary["long_bot_check"]
    ed_metrics = summary["endurance_summary"]
    telem = summary["training"]["main_s22_long4"]["search_telemetry"]
    rt = summary.get("fresh_redteam_long4_48k") or {}

    s21_48k = float(h2h["s22_vs_s21_long4_l4_48k"]["wr_pct"])
    s19_48k = float(h2h["s22_vs_s19_l4_48k"]["wr_pct"])
    s20_48k = float(h2h["s22_vs_s20_l4_48k"]["wr_pct"]) if "s22_vs_s20_l4_48k" in h2h else None

    h2h_ok = (
        s21_48k >= 50.0
        and s19_48k >= 50.0
        and (True if s20_48k is None else s20_48k >= 50.0)
    )

    frozen_worst_48k = float(frozen["worst_48k_wr_pct"])
    frozen_ok = frozen_worst_48k < REDTEAM_TARGET_WR_PCT

    vortex_wr = float(((bots.get("per_map") or {}).get("vortex") or {}).get("combined", {}).get("wr_pct", 0.0))
    mondrian_wr = float(((bots.get("per_map") or {}).get("mondrian") or {}).get("combined", {}).get("wr_pct", 0.0))
    l4_mean_wr = float(bots.get("train_r14_long4_mean_wr", 0.0))
    r14_l7_wr = float(bots.get("train_r14_long7_gm_pf_mean_wr", 0.0))
    ood_l4_wr = float(bots.get("ood25_long4_gm_pf_mean_wr", 0.0))
    bots_ok = (l4_mean_wr >= 97.5 and vortex_wr >= 97.0 and mondrian_wr >= 97.0 and ood_l4_wr >= 93.0)

    gate4_endurance_ok = (
        float(ed_metrics["brf_30_40_dv"]) >= 0.005
        and float(ed_metrics["brf_4x_42_joint_p_pct"]) >= 50.0
        and float(ed_metrics["gz_03_04_joint_p_pct"]) >= 15.0
        and float(ed_metrics["mirror_avg_round"]) >= 35.0
        and int(telem.get("nan_lines", 1)) == 0
        and int(telem.get("masked_regime_violations", 1)) == 0
    )
    target_headroom_ok = (
        float(ed_metrics["gz_03_04_joint_p_pct"]) >= 20.0
        and float(ed_metrics["brf_4x_42_joint_p_pct"]) >= 60.0
    )

    rt_ran = "best_wr_48k_pct" in rt
    rt_ok = (float(rt["best_wr_48k_pct"]) < REDTEAM_TARGET_WR_PCT) if rt_ran else True

    return {
        "direct_h2h": {
            "passed": h2h_ok,
            "vs_s21_long4_48k": s21_48k,
            "vs_s20_48k": s20_48k,
            "vs_s19_48k": s19_48k,
        },
        "frozen_endurance_gauntlet": {
            "passed": frozen_ok,
            "target_lt_pct": REDTEAM_TARGET_WR_PCT,
            "worst_48k_wr_pct": frozen_worst_48k,
            "worst_48k_breaker": frozen["worst_48k_breaker"],
            "mean_48k_wr_pct": float(frozen["mean_48k_wr_pct"]),
        },
        "long_bot_check": {
            "passed": bots_ok,
            "train_r14_long4_3bot_mean_wr": l4_mean_wr,
            "vortex_3bot_wr": vortex_wr,
            "mondrian_3bot_wr": mondrian_wr,
            "train_r14_long7_gm_pf_mean_wr": r14_l7_wr,
            "ood25_long4_gm_pf_mean_wr": ood_l4_wr,
        },
        "gate4_endurance_and_gz_floor": {
            "passed": gate4_endurance_ok,
            "target_headroom_passed": target_headroom_ok,
            **ed_metrics,
        },
        "optional_redteam_500u_48k": {
            "ran": rt_ran,
            "passed": rt_ok,
            "best_wr_48k_pct": (float(rt["best_wr_48k_pct"]) if rt_ran else None),
        },
        "all_gates_passed": bool(h2h_ok and frozen_ok and bots_ok and gate4_endurance_ok and rt_ok),
    }


def write_s22_markdown_report(summary: Mapping[str, Any], out_md: Path) -> None:
    sc = summary["scorecard"]
    s0 = summary["step0_setup"]
    sel = summary["step2_iterate_selection"]
    h2h = summary["direct_h2h"]
    frozen = summary["frozen_endurance_gauntlet"]
    bots = summary["long_bot_check"]
    ed_m = summary["endurance_summary"]
    rt = summary.get("fresh_redteam_long4_48k") or {}

    lines: List[str] = [
        "# S22 Long-4 Endurance Polish Report (`main_s22_long4.pt`)",
        "",
        f"- **Timestamp (UTC):** `{summary['timestamp_utc']}`",
        f"- **Warm-Start Checkpoint:** `{summary['init_ckpt']}`",
        f"- **Promoted Release Checkpoint:** `{summary['release_ckpt']}` (selected iterate: `{sel['selected_iterate']}`)",
        f"- **Training Config:** `{summary['updates']}u @ 48k`, `mode=35` (`81.25%` ext neural / `18.75%` native bot anchor), `N=256`, `T=256`, `H=240`, seed `{summary['seed']}`",
        f"- **Zero-Leakage Map Pool:** `100%` Long-4 (`{s0['map_pool_unique']}`, OOD25 leakage = `{s0['ood25_leakage']}`)",
        f"- **Persistent Fork Schedule:** `{100.0 * s0['fork_meta']['total_fork_prob_start']:.1f}% -> {100.0 * s0['fork_meta']['total_fork_prob_end']:.1f}%` "
        f"(persistent `10%` `brf_gz_ready` + `15% -> 5%` `r12_24_bridge` -> `75% -> 85%` pure R1)",
        f"- **Sparring Pool (`pool_s22_long4`):** `{s0['pool_count']}` members (`{s0['l4_breaker_mass_pct']:.1f}%` 6 breakers / `{s0['l4_champion_mass_pct']:.1f}%` 4 champions, `0.0%` rushers)",
        f"- **Overall Verdict:** `{'PASS' if sc['all_gates_passed'] else 'CHECK GATES'}`",
        "",
        "## 1. Step 2 — Iterate Selection (`{u250, u300, u350}`)",
        "",
        "| Iterate | Gate-4 Pass | Bots Pass | Worst 6-Brk @48k | Mean 6-Brk @48k | L4 Bots (Vortex/Mond) | `BRF dV` | `BRF_42` | `GZ 03->04` | Mirror AvgR |",
        "|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sel["ranking"]:
        mark = " **<-- SELECTED**" if row["iterate"] == sel["selected_iterate"] else ""
        lines.append(
            f"| `{row['iterate']}`{mark} | {'YES' if row['gate4_pass'] else 'NO'} | "
            f"{'YES' if row['bots_pass'] else 'NO'} | "
            f"{row['worst_6breaker_48k_wr_pct']:.2f}% (`{row['worst_6breaker_name']}`) | "
            f"{row['mean_6breaker_48k_wr_pct']:.2f}% | "
            f"{row['long4_bots_mean_wr']:.2f}% ({row['vortex_wr']:.1f}/{row['mondrian_wr']:.1f}%) | "
            f"{row['brf_30_40_dv']:+.4f} | {row['brf_4x_42_joint_p_pct']:.2f}% | "
            f"{row['gz_03_04_joint_p_pct']:.2f}% | R{row['mirror_avg_round']:.2f} |"
        )

    lines.extend([
        "",
        "## 2. Step 3A — Full 200g Frozen Long-4 Endurance Breaker Gauntlet (`@ 48k`)",
        "",
        "| Frozen Breaker (Attacker WR vs `main_s22_long4`) | `@ 48k` (`200g` mirrored) | Paired 95% CI |",
        "|---|---:|---:|",
    ])
    for brk_nm in frozen["breakers"]:
        rec = frozen["results_48k"][brk_nm]
        lines.append(
            f"| `{brk_nm}` | {rec['wr_pct']:.2f}% (`{rec['wdl']}`) | `{rec['paired_ci95_pct']}` |"
        )
    lines.extend([
        "",
        f"- **Worst Frozen Breaker @ 48k:** `{frozen['worst_48k_wr_pct']:.2f}%` (`{frozen['worst_48k_breaker']}`) | "
        f"**Mean:** `{frozen['mean_48k_wr_pct']:.2f}%`",
        "",
        "## 3. Step 3B — Direct Mirrored H2H (`main_s22_long4` vs Champions @ `48k`)",
        "",
        "| Opponent | Long-4 R1 @ 48k (`200g`) | Long-4 Forks @ 48k (`160g`) |",
        "|---|---:|---:|",
    ])
    for tag, disp in (("s21_long4", "main_s21_long4"), ("s20", "main_s20_search_v8"), ("s19", "main_s19_search_v7")):
        k48 = f"s22_vs_{tag}_l4_48k"
        kfk = f"s22_vs_{tag}_l4_forks"
        if k48 not in h2h:
            continue
        r48 = h2h[k48]
        rfk = h2h.get(kfk)
        fk_s = f"{rfk['wr_pct']:.2f}% (`{rfk['wdl']}`)" if rfk else "n/a"
        lines.append(f"| `{disp}` | {r48['wr_pct']:.2f}% (`{r48['wdl']}`) | {fk_s} |")

    lines.extend([
        "",
        "## 4. Step 3C — `TRAIN_R14` / `OOD25` Bot Check on All 12 `long_endurance` Maps (`@ 48k`)",
        "",
        f"- **`TRAIN_R14` Long-4 (3-bot GM/PF/DfaRef):** `{bots['train_r14_long4_mean_wr']:.2f}%` "
        f"(worst `{bots['train_r14_long4_worst_map']}` `{bots['train_r14_long4_worst_wr']:.2f}%`)",
        f"- **`TRAIN_R14` Long-7 (GM+PF / 3-bot):** `{bots['train_r14_long7_gm_pf_mean_wr']:.2f}%` / `{bots['train_r14_long7_mean_wr']:.2f}%`",
        f"- **`OOD25` Long-4 (`battle_park, battle_river, bloon_circles, treasure_hunt`, GM+PF / 3-bot):** "
        f"`{bots['ood25_long4_gm_pf_mean_wr']:.2f}%` / `{bots['ood25_long4_mean_wr']:.2f}%` "
        f"(worst `{bots['ood25_long4_worst_map']}` `{bots['ood25_long4_worst_wr']:.2f}%`)",
        "",
        "| Map | Split | GM+PF (`100g`) | 3-Bot (`150g`) | GM | PF | DfaRef |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for slug in LONG_ENDURANCE_12_SLUGS:
        pm = (bots.get("per_map") or {}).get(slug)
        if not pm:
            continue
        bb = pm["by_bot"]
        lines.append(
            f"| `{slug}` | `{pm['split']}` | {pm['combined_gm_pf']['wr_pct']:.2f}% | "
            f"{pm['combined']['wr_pct']:.2f}% | {bb['Grandmaster']['wr_pct']:.1f}% | "
            f"{bb['ProFarm']['wr_pct']:.1f}% | {bb['DfaReferenceBot']['wr_pct']:.1f}% |"
        )

    lines.extend([
        "",
        "## 5. Gate-4 Endurance & GZ Floor Telemetry (`main_s22_long4`)",
        "",
        f"- **`BRF 3-0 -> 4-0` Critic `dV_net`:** `{ed_m['brf_30_40_dv']:+.5f}` (Gate-4 `>= +0.005`)",
        f"- **`BRF 4-x -> 4-2` Joint Prob:** `{ed_m['brf_4x_42_joint_p_pct']:.2f}%` (Gate-4 `>= 50%`, target `>= 60%`)",
        f"- **`GZ 0-3 -> 0-4` Joint Prob:** `{ed_m['gz_03_04_joint_p_pct']:.2f}%` (Gate-4 `>= 15%`, target `>= 20%`)",
        f"- **Mirror Avg Round (`192g` @ 48k):** `R{ed_m['mirror_avg_round']:.2f}` "
        f"(`R35+={ed_m['mirror_pct_r35_plus']:.1f}%`, `R40+={ed_m['mirror_pct_r40_plus']:.1f}%`, "
        f"`R45+={ed_m['mirror_pct_r45_plus']:.1f}%`)",
        f"- **Peak Economy (`192g` @ 48k):** `4-0 BRF={ed_m['mirror_peak_40_brf']:.2f}`, "
        f"`4-2 BRF={ed_m['mirror_peak_42_brf']:.2f}`, `BIA={ed_m['mirror_peak_bia']:.2f}`, "
        f"`GZ built/g={ed_m['mirror_gz_built_per_game']:.3f}`",
        "",
    ])

    if "best_wr_48k_pct" in rt:
        lines.extend([
            f"## 6. Optional Standalone `{rt['updates']}u` `mode=0` Red-Team Long-4 @ `48k`",
            "",
            f"- **Best Iterate:** `{rt['best_iterate']}` | `@48k`: `{rt['best_wr_48k_pct']:.2f}%` (`{rt['best_wdl_48k']}`) | "
            f"`@42k`: `{rt['best_eval_42k']['wr_pct']:.2f}%` | Forks: `{rt['best_long4_forks_160g']['wr_pct']:.2f}%`",
            "",
        ])
    else:
        lines.extend([
            "## 6. Standalone Red-Team",
            "",
            "- Skipped by default (`--run-redteam=False`); Portfolio v3 runs the full `500u` `mode=0` Long-Endurance red-team directly after.",
            "",
        ])

    out_md.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_md.with_suffix(".md.tmp")
    tmp_p.write_text("\n".join(lines), encoding="utf-8")
    os.replace(tmp_p, out_md)


# =============================================================================
# MAIN ORCHESTRATOR
# =============================================================================

def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="S22 Long-4 Endurance Polish & GZ-Floor Restoration Orchestrator."
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="CPU-only pre-flight: build pool_s22_long4, write JSONs, validate zero leakage, PFSP weights, ForkStageScheduler & train_v5 CLI, then exit 0.",
    )
    ap.add_argument(
        "--init-ckpt",
        type=str,
        default=S21_LONG4_MAIN_REL,
        help=f"Warm-start checkpoint path (default: {S21_LONG4_MAIN_REL}).",
    )
    ap.add_argument(
        "--updates",
        type=int,
        default=DEFAULT_UPDATES,
        help=f"Step 1 training updates (default: {DEFAULT_UPDATES}).",
    )
    ap.add_argument(
        "--select-iterates",
        type=str,
        default="250,300,350",
        help="Comma-separated Step 2 candidate iterates to evaluate & select best from (default: 250,300,350).",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Base RNG seed (default: {DEFAULT_SEED}).",
    )
    ap.add_argument(
        "--run-redteam",
        action="store_true",
        default=False,
        help="Optional standalone 500u mode=0 redteam_long4_endurance @ 48k (default: False; Portfolio v3 runs full 500u mode=0 red-team).",
    )
    ap.add_argument(
        "--redteam-updates",
        type=int,
        default=DEFAULT_REDTEAM_UPDATES,
        help=f"Updates for optional --run-redteam (default: {DEFAULT_REDTEAM_UPDATES}).",
    )
    ap.add_argument(
        "--ckpt-root",
        type=str,
        default="checkpoints_s22_long4",
        help="Checkpoint root directory (default: checkpoints_s22_long4).",
    )
    ap.add_argument(
        "--log-root",
        type=str,
        default="logs/s22_long4_polish",
        help="Log & artifact root directory (default: logs/s22_long4_polish).",
    )
    ap.add_argument(
        "--report-md",
        type=str,
        default="docs/s22_long4_polish_report.md",
        help="Output markdown report path (default: docs/s22_long4_polish_report.md).",
    )
    ap.add_argument("--data-dir", type=str, default="data", help="Simulator data directory (default: data).")
    ap.add_argument("--skip-prune", action="store_true", help="Skip intermediate checkpoint cleanup in Step 4.")
    ap.add_argument("--h2h-worker-json", type=str, default="")
    ap.add_argument("--endurance-worker-json", type=str, default="")
    ap.add_argument("--bot-check-worker-json", type=str, default="")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    if args.h2h_worker_json:
        return run_h2h_worker(Path(args.h2h_worker_json))
    if args.endurance_worker_json:
        return run_s21_endurance_worker(Path(args.endurance_worker_json))
    if args.bot_check_worker_json:
        return run_long_endurance_bot_worker(Path(args.bot_check_worker_json))

    t_campaign_start = time.perf_counter()
    ckpt_root = REPO_ROOT / args.ckpt_root
    log_root = REPO_ROOT / args.log_root
    ckpt_root.mkdir(parents=True, exist_ok=True)
    log_root.mkdir(parents=True, exist_ok=True)
    campaign_log = log_root / "campaign.log"

    init_ckpt = Path(args.init_ckpt)
    if not init_ckpt.is_absolute():
        init_ckpt = REPO_ROOT / init_ckpt
    s19_ckpt = REPO_ROOT / S19_MAIN_REL
    s20_ckpt = REPO_ROOT / S20_MAIN_REL
    s21_ckpt = REPO_ROOT / S21_LONG4_MAIN_REL
    s15_ckpt = REPO_ROOT / S15_MAIN_REL
    long4_arch = REPO_ROOT / LONG4_ARCHIVE_REL
    for req_p in (init_ckpt, s19_ckpt, s21_ckpt, long4_arch):
        if not req_p.is_file():
            raise FileNotFoundError(f"Required input missing: {req_p}")

    select_iterates = resolve_select_iterates(int(args.updates), str(args.select_iterates))

    # =========================================================================
    # STEP 0 — Zero-Leakage 100% Long-4 Maps, pool_s22_long4 & Persistent Forks
    # =========================================================================
    step0 = setup_step0(
        ckpt_root=ckpt_root,
        log_root=log_root,
        campaign_log=campaign_log,
        updates=int(args.updates),
        redteam_updates=int(args.redteam_updates),
        data_dir=args.data_dir,
    )
    slot_paths: List[str] = step0["slot_paths"]
    pool_dir = Path(step0["pool_dir"])
    pool_names: List[str] = step0["pool_names"]
    breaker_names: List[str] = step0["breaker_names"]
    pfsp_init_path = Path(step0["pfsp_init_path"])
    fork_stages_path = Path(step0["fork_stages_path"])
    rt_fork_path = Path(step0["rt_fork_path"])

    active_sets: Dict[str, Set[str]] = {
        "OFF": set(),
        "L4": {nm for nm, w in step0["weights_l4"].items() if w > 0.0},
        "MM": {nm for nm, w in step0["weights_l4"].items() if w > 0.0},
    }

    long4_paths = resolve_map_paths(S22_LONG4_TRAIN_SLUGS, maps_dir=str(Path(args.data_dir) / "maps"))
    train_dir = ckpt_root / "main_s22_long4_run"
    train_log = log_root / "train_main_s22_long4.log"
    main_s22_release = ckpt_root / "main_s22_long4.pt"

    train_cmd = build_train_s22_long4_cmd(
        slot_paths=slot_paths,
        init_ckpt=init_ckpt,
        pool_dir=pool_dir,
        pfsp_init_path=pfsp_init_path,
        fork_stages_path=fork_stages_path,
        save_dir=train_dir,
        log_file=train_log,
        updates=int(args.updates),
        seed=int(args.seed),
        data_dir=args.data_dir,
    )

    # Strict CPU pre-flight validation of exact rl.train_v5 CLI arguments!
    parsed_v5 = parse_train_v5_args(train_cmd[3:])
    assert int(parsed_v5.mode) == 35
    assert int(parsed_v5.num_envs) == 256
    assert int(parsed_v5.rollout_steps) == 256
    assert int(parsed_v5.updates) == int(args.updates)
    assert int(parsed_v5.max_ticks) == 48000
    assert int(parsed_v5.search_h) == 240
    assert float(parsed_v5.shaping) == 0.0
    assert float(parsed_v5.kl_anchor_coef) == 0.0
    assert bool(parsed_v5.sim2real) is True
    assert bool(parsed_v5.forbid_subbrf_farm_p2) is False
    assert int(parsed_v5.pfsp_offside_slots) == 0
    assert int(parsed_v5.pfsp_long4_slots) == 8
    assert int(parsed_v5.pfsp_k_sim) == 8
    assert bool(parsed_v5.pfsp_regime_scoped) is True
    assert str(parsed_v5.pfsp_mode) == "nash_adapt"

    if args.dry_run:
        assert len(slot_paths) == 4
        assert len(step0["leak_audit"]["offending_slugs"]) == 0
        assert "--forbid-subbrf-farm-p2" not in train_cmd
        assert "--reset-ace-p2-crater-lift" not in train_cmd
        assert "--reset-critic-farm-inc-res-only" not in train_cmd
        assert "--sim2real" in train_cmd
        assert "--wait1-only" in train_cmd
        assert "--disable-reserve" in train_cmd
        assert "--no-dual-selfplay" in train_cmd
        assert "--pfsp-regime-scoped" in train_cmd
        assert "--pfsp-continuous-severity" in train_cmd
        assert "--search-probe-ptr" in train_cmd
        assert "--force-macro-probe" in train_cmd
        assert abs(sum(step0["weights_l4"].values()) - 1.0) < 1e-6

        # Re-read both written JSONs from disk and validate strictly with rl.train_v5 loaders!
        disk_pfsp = json.loads(pfsp_init_path.read_text(encoding="utf-8"))
        load_and_validate_pfsp_init_weights(
            disk_pfsp,
            league_names=pool_names,
            default_single_cap=SINGLE_CAP_L4,
            default_regime_scoped=True,
            allow_unknown_keys=False,
            pfsp_mode="nash_adapt",
        )
        disk_sched = ForkStageScheduler.from_json(fork_stages_path)
        assert float(disk_sched.resolve(int(args.updates))["fork_prob"]) >= READY_FORK_FLOOR_PROB

        print(json.dumps({
            "dry_run": "PASS",
            "c_free_gb": step0["c_free_gb_start"],
            "init_ckpt": str(init_ckpt),
            "updates": int(args.updates),
            "select_iterates": list(select_iterates),
            "run_redteam": bool(args.run_redteam),
            "map_pool_slots": len(slot_paths),
            "map_pool_unique": step0["leak_audit"]["unique_slugs"],
            "zero_leakage_ok": step0["leak_audit"]["ok"],
            "ood25_leakage": len(step0["leak_audit"]["offending_slugs"]),
            "long_endurance_eval_maps": {
                "train_r14_long7": list(LONG_ENDURANCE_TRAIN_R14_SLUGS),
                "ood25_long4": list(LONG_ENDURANCE_OOD25_SLUGS),
                "total_12": list(LONG_ENDURANCE_12_SLUGS),
            },
            "pool_s22_long4_dir": str(pool_dir),
            "pool_s22_long4_count": len(pool_names),
            "pool_s22_long4_breakers": breaker_names,
            "pool_s22_long4_champions": step0["champion_names"],
            "pool_s22_long4_sources": step0["pool_sources"],
            "skipped_optional": step0["skipped_optional"],
            "legacy_long4_breaker": step0["legacy_long4_breaker"],
            "l4_breaker_mass_pct": step0["l4_breaker_mass_pct"],
            "l4_champion_mass_pct": step0["l4_champion_mass_pct"],
            "weights_l4": step0["weights_l4"],
            "pfsp_init_weights_json": str(pfsp_init_path),
            "fork_stages_json": str(fork_stages_path),
            "fork_meta": step0["fork_meta"],
            "train_cmd": train_cmd,
        }, indent=2))
        return 0

    _mark_done(log_root, "step0_setup", {
        "c_free_gb": step0["c_free_gb_start"],
        "pool_s22_long4_count": len(pool_names),
        "init_ckpt": str(init_ckpt),
        "select_iterates": list(select_iterates),
    })

    # =========================================================================
    # STEP 1 — Train 350u @ 48k & Stage Candidate Iterates {u250, u300, u350}
    # =========================================================================
    train_meta_path = log_root / "train_meta.json"
    train_meta: Dict[str, Any] = (
        json.loads(train_meta_path.read_text(encoding="utf-8")) if train_meta_path.is_file() else {}
    )
    staged_iterates: Dict[str, Path] = {f"u{u}": ckpt_root / f"ckpt_u{u}.pt" for u in select_iterates}
    all_staged_present = all(p.is_file() for p in staged_iterates.values())

    if not _done_marker(log_root, "step1_train").is_file() or (not all_staged_present and not main_s22_release.is_file()):
        _log(
            f"=== STEP 1: Training s22_long4_polish ({args.updates}u, mode=35, max_ticks=48000, H=240, "
            f"persistent 10% ready + 15%->5% bridge forks, pool_s22_long4[{len(pool_names)}]) ===",
            campaign_log,
        )
        t_wall = _run_cmd(train_cmd, label="train:main_s22_long4")
        for u in select_iterates:
            src_u = train_dir / f"ckpt_u{u}.pt"
            if not src_u.is_file() and u == int(args.updates) and (train_dir / "latest.pt").is_file():
                src_u = train_dir / "latest.pt"
            if not src_u.is_file():
                raise FileNotFoundError(f"Expected Step 1 iterate checkpoint missing: {src_u}")
            _link_or_copy(src_u, staged_iterates[f"u{u}"])
        train_meta["main_s22_long4"] = {
            "updates": int(args.updates),
            "wall_s": t_wall,
            "completed_utc": _utc_now(),
            "init_ckpt": str(init_ckpt),
            "staged_iterates": {k: str(v) for k, v in staged_iterates.items()},
            "log_file": str(train_log),
            "metrics_jsonl": str(train_dir / "train_metrics.jsonl"),
        }
        _write_json_atomic(train_meta_path, train_meta)
        _mark_done(log_root, "step1_train", {
            "wall_s": t_wall,
            "staged_iterates": {k: str(v) for k, v in staged_iterates.items()},
        })

    search_telem = parse_s21_training_telemetry(
        train_log,
        active_sets=active_sets,
        metrics_jsonl=(train_dir / "train_metrics.jsonl"),
        pure_r1_start_upd=max(0, int(args.updates) - 100),
        total_updates=int(args.updates),
    )
    train_meta.setdefault("main_s22_long4", {})["search_telemetry"] = search_telem
    train_meta["main_s22_long4"]["nan_lines"] = search_telem["nan_lines"]
    train_meta["main_s22_long4"]["masked_regime_violations"] = search_telem["masked_regime_violations"]
    _write_json_atomic(train_meta_path, train_meta)
    _log(
        f"Step 1 complete: wall={train_meta['main_s22_long4'].get('wall_s')}s | "
        f"PFSP rotations={search_telem.get('pfsp_rotations_by_regime')} "
        f"masked_violations={search_telem['masked_regime_violations']} | "
        f"search_rounds={search_telem['count']} Q_spread={search_telem.get('q_spread_mean_avg')} | "
        f"NaNs={search_telem['nan_lines']}",
        campaign_log,
    )
    if search_telem["nan_lines"] != 0:
        raise RuntimeError(f"Non-zero NaN lines ({search_telem['nan_lines']}) in {train_log}")
    if search_telem["masked_regime_violations"] != 0:
        raise RuntimeError(
            f"Masked-regime PFSP rotation violation(s): {search_telem['masked_regime_violation_samples']}"
        )

    # =========================================================================
    # STEP 2 — Select Best Iterate across {u250, u300, u350} & Promote Winner
    # =========================================================================
    step2_path = log_root / "step2_iterate_selection.json"
    if _done_marker(log_root, "step2_select_iterate").is_file() and step2_path.is_file() and main_s22_release.is_file():
        step2_res = json.loads(step2_path.read_text(encoding="utf-8"))
    else:
        _log(
            f"=== STEP 2: Screening Iterates {list(staged_iterates.keys())} on 6-Breaker Gauntlet (48k) + "
            f"Long-4 Bots + Endurance Diagnostics (BRF dV / BRF_42 / GZ / Mirror AvgR) ===",
            campaign_log,
        )
        # 2A: 6-breaker Frozen Long-4 Gauntlet @ 48k (120g mirrored per breaker per iterate)
        sel_pairs: List[Dict[str, Any]] = []
        for i_idx, (it_tag, it_ckpt) in enumerate(staged_iterates.items()):
            for b_idx, brk_nm in enumerate(breaker_names):
                brk_p = pool_dir / f"{brk_nm}.pt"
                sel_pairs.append({
                    "label": f"{it_tag}::{brk_nm}",
                    "ckpt_a": str(brk_p),
                    "ckpt_b": str(it_ckpt),
                    "map_paths": list(long4_paths),
                    "n_games": 120,
                    "batch_size": 60,
                    "max_ticks": 48000,
                    "seed": int(args.seed) + 200 + i_idx * 30 + b_idx,
                })
        sel_h2h_all, _ = run_h2h_chunked(
            sel_pairs,
            work_dir=log_root / "h2h",
            tag="step2_select_6brk",
            data_dir=args.data_dir,
            log_file=campaign_log,
        )

        # 2B & 2C: Long-4 Bots + Endurance Diagnostics per iterate (resumable per file!)
        cand_records: Dict[str, Any] = {}
        for i_idx, (it_tag, it_ckpt) in enumerate(staged_iterates.items()):
            bots_p = log_root / f"step2_long4_bots_{it_tag}.json"
            if not bots_p.is_file():
                job_b = log_root / f"step2_long4_bots_{it_tag}_job.json"
                _write_json_atomic(job_b, {
                    "data_dir": args.data_dir,
                    "label": f"s22_{it_tag}",
                    "ckpt": str(it_ckpt),
                    "map_slugs": list(S22_LONG4_TRAIN_SLUGS),
                    "games_per_map": 50,
                    "max_ticks": 48000,
                    "seed": int(args.seed) + 300 + i_idx * 25,
                    "out_json": str(bots_p),
                    "log_file": str(campaign_log),
                })
                _run_cmd(
                    [PY_EXE, str(Path(__file__).resolve()), "--bot-check-worker-json", str(job_b)],
                    log_path=log_root / f"step2_long4_bots_{it_tag}.log",
                    label=f"step2_bots:{it_tag}",
                )
            bots_data = json.loads(bots_p.read_text(encoding="utf-8"))

            ed_p = log_root / f"step2_endurance_{it_tag}.json"
            if not ed_p.is_file():
                job_e = log_root / f"step2_endurance_{it_tag}_job.json"
                _write_json_atomic(job_e, {
                    "data_dir": args.data_dir,
                    "label": f"s22_{it_tag}",
                    "v5_ckpt": str(it_ckpt),
                    "long4_archive": str(long4_arch),
                    "max_ticks": 48000,
                    "run_forks_vs_bots": False,
                    "seed": int(args.seed) + 400 + i_idx * 25,
                    "out_json": str(ed_p),
                    "log_file": str(campaign_log),
                })
                _run_cmd(
                    [PY_EXE, str(Path(__file__).resolve()), "--endurance-worker-json", str(job_e)],
                    log_path=log_root / f"step2_endurance_{it_tag}.log",
                    label=f"step2_endurance:{it_tag}",
                )
            ed_data = json.loads(ed_p.read_text(encoding="utf-8"))
            ed_metrics = extract_endurance_summary_metrics(ed_data)

            brk_map = {nm: sel_h2h_all[f"{it_tag}::{nm}"] for nm in breaker_names}
            worst_b = max(brk_map, key=lambda k: float(brk_map[k]["wr_pct"]))
            mean_b = round(sum(float(v["wr_pct"]) for v in brk_map.values()) / max(1, len(brk_map)), 2)

            cand_records[it_tag] = {
                "ckpt": str(it_ckpt),
                "endurance_json": str(ed_p),
                "long4_bots_json": str(bots_p),
                "endurance_metrics": ed_metrics,
                "long4_bots": bots_data,
                "frozen_6breaker_48k": {
                    "breakers": list(breaker_names),
                    "results_48k": brk_map,
                    "worst_48k_breaker": worst_b,
                    "worst_48k_wr_pct": float(brk_map[worst_b]["wr_pct"]),
                    "mean_48k_wr_pct": mean_b,
                },
            }

        best_it, sel_ranking = select_best_iterate(cand_records)
        shutil.copy2(staged_iterates[best_it], main_s22_release)
        step2_res = {
            **sel_ranking,
            "promoted_ckpt": str(main_s22_release),
            "promoted_source_ckpt": str(staged_iterates[best_it]),
            "promoted_endurance_json": cand_records[best_it]["endurance_json"],
            "candidates": {
                k: {
                    "ckpt": v["ckpt"],
                    "endurance_json": v["endurance_json"],
                    "endurance_metrics": v["endurance_metrics"],
                    "frozen_6breaker_48k": v["frozen_6breaker_48k"],
                    "long4_bots_mean_wr": v["long4_bots"]["train_r14_long4_mean_wr"],
                    "long4_bots_worst_map": v["long4_bots"]["train_r14_long4_worst_map"],
                    "long4_bots_worst_wr": v["long4_bots"]["train_r14_long4_worst_wr"],
                }
                for k, v in cand_records.items()
            },
        }
        _write_json_atomic(step2_path, step2_res)
        _mark_done(log_root, "step2_select_iterate", {
            "selected_iterate": best_it,
            "promoted_ckpt": str(main_s22_release),
        })

    selected_it = str(step2_res["selected_iterate"])
    winner_ed_path = Path(step2_res["promoted_endurance_json"])
    winner_ed_full = json.loads(winner_ed_path.read_text(encoding="utf-8"))
    winner_ed_metrics = extract_endurance_summary_metrics(winner_ed_full)
    _log(
        f"Step 2 Promoted: {selected_it} -> {main_s22_release} | "
        f"BRF_dV={winner_ed_metrics['brf_30_40_dv']:+.4f} BRF42={winner_ed_metrics['brf_4x_42_joint_p_pct']:.2f}% "
        f"GZ={winner_ed_metrics['gz_03_04_joint_p_pct']:.2f}% MirrorAvgR=R{winner_ed_metrics['mirror_avg_round']:.2f}",
        campaign_log,
    )

    # =========================================================================
    # STEP 3 — Full 200g Frozen Breakers + Direct H2H {s19,s20,s21} + 12-Map Bots
    # =========================================================================
    step3_frozen_path = log_root / "step3a_frozen_endurance_gauntlet_200g.json"
    if _done_marker(log_root, "step3a_frozen_200g").is_file() and step3_frozen_path.is_file():
        frozen_gauntlet = json.loads(step3_frozen_path.read_text(encoding="utf-8"))
    else:
        eval_breakers: List[Tuple[str, Path]] = [(nm, pool_dir / f"{nm}.pt") for nm in breaker_names]
        if step0["legacy_long4_breaker"]:
            eval_breakers.append(("long4_endurance", Path(step0["legacy_long4_breaker"])))
        _log(
            f"=== STEP 3A: Full 200g Frozen Endurance Gauntlet @ 48k vs {[b[0] for b in eval_breakers]} ===",
            campaign_log,
        )
        f_pairs = [
            {
                "label": f"48k::{b_nm}",
                "ckpt_a": str(b_p),
                "ckpt_b": str(main_s22_release),
                "map_paths": list(long4_paths),
                "n_games": 200,
                "batch_size": 100,
                "max_ticks": 48000,
                "seed": int(args.seed) + 500 + b_i,
            }
            for b_i, (b_nm, b_p) in enumerate(eval_breakers)
        ]
        f_res, _ = run_h2h_chunked(
            f_pairs,
            work_dir=log_root / "h2h",
            tag="step3a_frozen_200g",
            data_dir=args.data_dir,
            log_file=campaign_log,
        )
        res_48k = {b_nm: f_res[f"48k::{b_nm}"] for b_nm, _ in eval_breakers}
        w48_nm = max(res_48k, key=lambda k: float(res_48k[k]["wr_pct"]))
        mean48 = round(sum(float(v["wr_pct"]) for v in res_48k.values()) / max(1, len(res_48k)), 2)
        frozen_gauntlet = {
            "breakers": [b_nm for b_nm, _ in eval_breakers],
            "results_48k": res_48k,
            "worst_48k_breaker": w48_nm,
            "worst_48k_wr_pct": float(res_48k[w48_nm]["wr_pct"]),
            "mean_48k_wr_pct": mean48,
        }
        _write_json_atomic(step3_frozen_path, frozen_gauntlet)
        _mark_done(log_root, "step3a_frozen_200g", {
            "worst_48k_breaker": w48_nm,
            "worst_48k_wr_pct": frozen_gauntlet["worst_48k_wr_pct"],
        })

    step3_h2h_path = log_root / "step3b_direct_h2h_48k.json"
    if _done_marker(log_root, "step3b_direct_h2h").is_file() and step3_h2h_path.is_file():
        direct_h2h = json.loads(step3_h2h_path.read_text(encoding="utf-8"))
    else:
        _log("=== STEP 3B: Direct Mirrored H2H vs {s21_long4, s20, s19} @ 48k (R1 + Long-4 Forks) ===", campaign_log)
        champs: List[Tuple[str, Path]] = [("s21_long4", s21_ckpt), ("s19", s19_ckpt)]
        if s20_ckpt.is_file():
            champs.insert(1, ("s20", s20_ckpt))
        direct_pairs: List[Dict[str, Any]] = []
        fork_pairs: List[Dict[str, Any]] = []
        for idx, (tag, opp_p) in enumerate(champs):
            direct_pairs.append({
                "label": f"s22_vs_{tag}_l4_48k",
                "ckpt_a": str(main_s22_release),
                "ckpt_b": str(opp_p),
                "map_paths": list(long4_paths),
                "n_games": 200,
                "batch_size": 100,
                "max_ticks": 48000,
                "seed": int(args.seed) + 550 + idx * 10,
            })
            fork_pairs.append({
                "label": f"s22_vs_{tag}_l4_forks",
                "ckpt_a": str(main_s22_release),
                "ckpt_b": str(opp_p),
                "archive": str(long4_arch),
                "snaps_per_map": 20,  # 20 x 4 maps x 2 seats = 160g
                "max_ticks": 48000,
                "seed": int(args.seed) + 555 + idx * 10,
            })
        res_p, res_f = run_h2h_chunked(
            direct_pairs,
            work_dir=log_root / "h2h",
            tag="step3b_direct_h2h",
            fork_h2h_pairs=fork_pairs,
            data_dir=args.data_dir,
            log_file=campaign_log,
        )
        direct_h2h = {**res_p, **res_f}
        _write_json_atomic(step3_h2h_path, direct_h2h)
        _mark_done(log_root, "step3b_direct_h2h", {"keys": list(direct_h2h.keys())})

    step3_bots_path = log_root / "step3c_long_endurance_12map_bots.json"
    multimap_compat_path = log_root / "eval_multimap_s22_long4.json"
    if _done_marker(log_root, "step3c_long_endurance_bots").is_file() and step3_bots_path.is_file():
        long_bot_check = json.loads(step3_bots_path.read_text(encoding="utf-8"))
    else:
        _log(
            "=== STEP 3C: Full TRAIN_R14 / OOD25 Bot Check across All 12 `long_endurance` Maps @ 48k ===",
            campaign_log,
        )
        bot_job = log_root / "step3c_long_endurance_bots_job.json"
        _write_json_atomic(bot_job, {
            "data_dir": args.data_dir,
            "label": "main_s22_long4",
            "ckpt": str(main_s22_release),
            "map_slugs": list(LONG_ENDURANCE_12_SLUGS),
            "games_per_map": 50,
            "max_ticks": 48000,
            "seed": int(args.seed) + 600,
            "out_json": str(step3_bots_path),
            "multimap_out_json": str(multimap_compat_path),
            "log_file": str(campaign_log),
        })
        _run_cmd(
            [PY_EXE, str(Path(__file__).resolve()), "--bot-check-worker-json", str(bot_job)],
            log_path=log_root / "step3c_long_endurance_bots.log",
            label="bot_check:long_endurance_12_48k",
        )
        long_bot_check = json.loads(step3_bots_path.read_text(encoding="utf-8"))
        _mark_done(log_root, "step3c_long_endurance_bots", {
            "train_r14_long4_mean_wr": long_bot_check["train_r14_long4_mean_wr"],
            "train_r14_long7_gm_pf_mean_wr": long_bot_check["train_r14_long7_gm_pf_mean_wr"],
            "ood25_long4_gm_pf_mean_wr": long_bot_check["ood25_long4_gm_pf_mean_wr"],
            "multimap_compat_json": str(multimap_compat_path),
        })

    # =========================================================================
    # OPTIONAL — Standalone 500u mode=0 Red-Team (--run-redteam, default False)
    # =========================================================================
    fresh_rt: Dict[str, Any] = {
        "skipped": True,
        "reason": "Skipped standalone 500u red-team by default (Portfolio v3 runs full 500u mode=0 red-team); pass --run-redteam to enable.",
    }
    target_s22_dir = ckpt_root / "target_main_s22_long4"
    if args.run_redteam:
        if not s15_ckpt.is_file():
            raise FileNotFoundError(f"Required red-team init checkpoint missing: {s15_ckpt}")
        target_s22_dir.mkdir(parents=True, exist_ok=True)
        for old in target_s22_dir.glob("*.pt"):
            if old.name != "main_s22_long4.pt":
                old.unlink()
        _link_or_copy(main_s22_release, target_s22_dir / "main_s22_long4.pt")

        rt_eval_path = log_root / "step3d_redteam_long4_48k.json"
        if _done_marker(log_root, "step3d_redteam_long4_48k").is_file() and rt_eval_path.is_file():
            fresh_rt = json.loads(rt_eval_path.read_text(encoding="utf-8"))
        else:
            rt_dir = ckpt_root / "redteam_long4_endurance"
            rt_log = log_root / "train_redteam_long4_endurance_48k.log"
            rt_best_pt = rt_dir / "best.pt"
            rt_upds = int(args.redteam_updates)
            rt_iters = tuple(u for u in range(100, rt_upds + 1, 100))
            if rt_upds not in rt_iters:
                rt_iters = rt_iters + (rt_upds,)
            final_rt_it = rt_dir / f"ckpt_u{rt_upds}.pt"

            train_wall_s = 0.0
            if not rt_best_pt.is_file() and not final_rt_it.is_file():
                _log(
                    f"=== OPTIONAL RED-TEAM: Fresh {rt_upds}u mode=0 redteam_long4_endurance @ 48k ===",
                    campaign_log,
                )
                rt_cmd = build_redteam_long4_48k_cmd(
                    init_ckpt=s15_ckpt,
                    target_dir=target_s22_dir,
                    save_dir=rt_dir,
                    log_file=rt_log,
                    fork_stages_json=rt_fork_path,
                    seed=int(args.seed) + 701,
                    updates=rt_upds,
                    data_dir=args.data_dir,
                )
                train_wall_s = _run_cmd(rt_cmd, label=f"redteam_l4_48k:{rt_upds}u")

            pairs_48k: List[Dict[str, Any]] = []
            iter_paths: Dict[str, Path] = {}
            for u in rt_iters:
                p_u = rt_dir / f"ckpt_u{u}.pt"
                if not p_u.is_file() and u == rt_upds and (rt_dir / "latest.pt").is_file():
                    p_u = rt_dir / "latest.pt"
                if not p_u.is_file():
                    raise FileNotFoundError(f"Missing red-team iterate: {p_u}")
                iter_paths[f"u{u}"] = p_u
                pairs_48k.append({
                    "label": f"rt_l4_48k:u{u}",
                    "ckpt_a": str(p_u),
                    "ckpt_b": str(main_s22_release),
                    "map_paths": list(long4_paths),
                    "n_games": 200,
                    "batch_size": 100,
                    "max_ticks": 48000,
                    "seed": int(args.seed) + 750 + (u // 100),
                })
            h2h_48k, _ = run_h2h_chunked(
                pairs_48k, work_dir=log_root / "h2h", tag="step3d_rt_48k", data_dir=args.data_dir, log_file=campaign_log
            )
            iter_map_48k = {f"u{u}": h2h_48k[f"rt_l4_48k:u{u}"] for u in rt_iters}
            best_it = max(iter_map_48k, key=lambda k: float(iter_map_48k[k]["wr_pct"]))
            shutil.copy2(iter_paths[best_it], rt_best_pt)

            res_42k_best, res_fk_best = run_h2h_chunked(
                [{
                    "label": f"rt_l4_best_{best_it}_42k",
                    "ckpt_a": str(rt_best_pt),
                    "ckpt_b": str(main_s22_release),
                    "map_paths": list(long4_paths),
                    "n_games": 200,
                    "batch_size": 100,
                    "max_ticks": 42000,
                    "seed": int(args.seed) + 790,
                }],
                work_dir=log_root / "h2h",
                tag="step3d_rt_best_42k_forks",
                fork_h2h_pairs=[{
                    "label": f"rt_l4_best_{best_it}_forks_160g",
                    "ckpt_a": str(rt_best_pt),
                    "ckpt_b": str(main_s22_release),
                    "archive": str(long4_arch),
                    "snaps_per_map": 20,
                    "max_ticks": 48000,
                    "seed": int(args.seed) + 795,
                }],
                data_dir=args.data_dir,
                log_file=campaign_log,
            )
            fresh_rt = {
                "name": "redteam_long4_endurance",
                "mode": 0,
                "updates": rt_upds,
                "max_ticks": 48000,
                "init_ckpt": str(s15_ckpt),
                "seed": int(args.seed) + 701,
                "train_wall_s": train_wall_s,
                "train_curve": _parse_train_curve(rt_log),
                "iterates_48k": iter_map_48k,
                "best_iterate": best_it,
                "best_ckpt": str(rt_best_pt),
                "best_wr_48k_pct": float(iter_map_48k[best_it]["wr_pct"]),
                "best_wdl_48k": str(iter_map_48k[best_it]["wdl"]),
                "best_paired_ci95_48k_pct": iter_map_48k[best_it]["paired_ci95_pct"],
                "best_eval_42k": res_42k_best[f"rt_l4_best_{best_it}_42k"],
                "best_long4_forks_160g": res_fk_best[f"rt_l4_best_{best_it}_forks_160g"],
                "target_lt_pct": REDTEAM_TARGET_WR_PCT,
            }
            _write_json_atomic(rt_eval_path, fresh_rt)
            _mark_done(log_root, "step3d_redteam_long4_48k", {
                "best_iterate": best_it,
                "best_wr_48k_pct": fresh_rt["best_wr_48k_pct"],
            })

    # =========================================================================
    # STEP 4 — Disk Cleanup, Portfolio-Compatible summary.json & Markdown Report
    # =========================================================================
    pruned_files, pruned_bytes = 0, 0
    if not args.skip_prune and main_s22_release.is_file():
        if target_s22_dir.is_dir():
            for f in target_s22_dir.rglob("*"):
                if f.is_file():
                    pruned_files += 1
                    pruned_bytes += f.stat().st_size
            shutil.rmtree(target_s22_dir, ignore_errors=True)
        for staged_p in staged_iterates.values():
            if staged_p.is_file():
                pruned_files += 1
                pruned_bytes += staged_p.stat().st_size
                staged_p.unlink()
        if train_dir.is_dir():
            for pat in ("ckpt_u*.pt", "latest.pt"):
                for f in train_dir.glob(pat):
                    pruned_files += 1
                    pruned_bytes += f.stat().st_size
                    f.unlink()
        rt_dir_p = ckpt_root / "redteam_long4_endurance"
        if rt_dir_p.is_dir() and (rt_dir_p / "best.pt").is_file():
            for pat in ("ckpt_u*.pt", "latest.pt"):
                for f in rt_dir_p.glob(pat):
                    pruned_files += 1
                    pruned_bytes += f.stat().st_size
                    f.unlink()

    c_free_end = _c_free_gb()
    total_wall_s = round(time.perf_counter() - t_campaign_start, 2)

    # Exact `load_candidate_telemetry` compatibility: expose BOTH nested `main_s22_long4`
    # AND top-level `mirror_192g` + `ptr_and_critic_probe` under `endurance_diagnostics`!
    endurance_diag_payload: Dict[str, Any] = {
        "main_s22_long4": winner_ed_full,
        "mirror_192g": winner_ed_full.get("mirror_192g") or {},
        "ptr_and_critic_probe": winner_ed_full.get("ptr_and_critic_probe") or {},
        "mondrian_500snap_probe": {
            "brf_30_40_dv": winner_ed_metrics["brf_30_40_dv"],
            "brf_4x_to_42_joint_p_pct": winner_ed_metrics["brf_4x_42_joint_p_pct"],
            "gz_03_to_04_joint_p_pct": winner_ed_metrics["gz_03_04_joint_p_pct"],
        },
    }

    summary: Dict[str, Any] = {
        "schema": "s22_long4_polish_summary_v1",
        "timestamp_utc": _utc_now(),
        "total_wall_s": total_wall_s,
        "updates": int(args.updates),
        "seed": int(args.seed),
        "run_redteam": bool(args.run_redteam),
        "redteam_updates": int(args.redteam_updates),
        "init_ckpt": str(init_ckpt),
        "release_ckpt": str(main_s22_release),
        "selected_iterate": selected_it,
        "eval_multimap_json": str(multimap_compat_path),
        "step0_setup": {
            "c_free_gb_start": step0["c_free_gb_start"],
            "map_pool_slots": len(slot_paths),
            "map_pool_unique": step0["leak_audit"]["unique_slugs"],
            "ood25_leakage": len(step0["leak_audit"]["offending_slugs"]),
            "pool_count": len(pool_names),
            "pool_names": pool_names,
            "breaker_names": breaker_names,
            "champion_names": step0["champion_names"],
            "l4_breaker_mass_pct": step0["l4_breaker_mass_pct"],
            "l4_champion_mass_pct": step0["l4_champion_mass_pct"],
            "weights_l4": step0["weights_l4"],
            "pfsp_init_path": str(pfsp_init_path),
            "fork_stages_path": str(fork_stages_path),
            "fork_meta": step0["fork_meta"],
        },
        "training": train_meta,
        "step2_iterate_selection": step2_res,
        "direct_h2h": direct_h2h,
        "frozen_endurance_gauntlet": frozen_gauntlet,
        "long_bot_check": long_bot_check,
        "endurance_summary": winner_ed_metrics,
        "endurance_diagnostics": endurance_diag_payload,
        "fresh_redteam_long4_48k": fresh_rt,
        "disk_hygiene": {
            "pruned_files": pruned_files,
            "pruned_gb": round(pruned_bytes / (1024 ** 3), 3),
            "c_drive_free_gb_start": step0["c_free_gb_start"],
            "c_drive_free_gb_end": c_free_end,
        },
    }
    summary["scorecard"] = evaluate_s22_scorecard(summary)

    summary_path = log_root / "summary.json"
    _write_json_atomic(summary_path, summary)
    report_path = REPO_ROOT / args.report_md
    write_s22_markdown_report(summary, report_path)
    _mark_done(log_root, "step4_finalize", {
        "summary_json": str(summary_path),
        "report_md": str(report_path),
        "all_gates_passed": summary["scorecard"]["all_gates_passed"],
    })

    sc = summary["scorecard"]
    _log(
        f"=== S22 LONG-4 POLISH COMPLETE === wall={total_wall_s:.1f}s | selected={selected_it} | "
        f"H2H={sc['direct_h2h']['passed']} Frozen={sc['frozen_endurance_gauntlet']['passed']} "
        f"(worst48k={sc['frozen_endurance_gauntlet']['worst_48k_wr_pct']:.2f}%) "
        f"Bots={sc['long_bot_check']['passed']} Gate4={sc['gate4_endurance_and_gz_floor']['passed']} "
        f"(GZ={winner_ed_metrics['gz_03_04_joint_p_pct']:.2f}%, BRF42={winner_ed_metrics['brf_4x_42_joint_p_pct']:.2f}%) | "
        f"ALL={sc['all_gates_passed']} | Pruned {pruned_files} files ({summary['disk_hygiene']['pruned_gb']:.2f} GB) | "
        f"C: free={c_free_end:.2f} GB -> {summary_path}",
        campaign_log,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
