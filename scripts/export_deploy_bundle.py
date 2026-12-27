"""
Production Deploy Bundle Exporter & CPU Live-Adapter Verifier (`scripts/export_deploy_bundle.py`).

Converts any solved `payoff_*_deploy_minimax.json` (or QRE / Nash payoff JSON) into a verified,
self-contained `deploy_bundle.json` directly consumable by BOTH:
  - `btdb_live/v5_adapter.py` & `btdb_live/run_live.py --v5-ensemble-json <bundle.json>`
  - `scripts/eval_r14_multimap_suite.py --ensemble-json <bundle.json>`

CPU-only by design: inspects checkpoints via `torch.load(..., map_location="cpu")` and optionally
runs a 1-tick synthetic CPU live forward pass for every active ensemble member via
`btdb_live.v5_adapter.V5LiveAgent` when `--verify-load-cpu` is supplied.

Usage:
  .venv/Scripts/python.exe scripts/export_deploy_bundle.py \\
    --payoff-json logs/r12_qre_psro/psro/payoff_gen1_post_main_deploy_minimax.json \\
    --out deploy_bundle.json \\
    --min-weight 1e-4 \\
    --verify-load-cpu
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import math
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


BUNDLE_SCHEMA = "v5_deploy_bundle_v1"
ROUTER_SCHEMA = "v5_deploy_router_v1"
WEIGHT_DRIFT_TOL = 1e-6
WEIGHT_ROUND_DIGITS = 9

VALID_STRATEGY_Z: Tuple[str, ...] = ("uncond", "rush", "farm", "macro", "zero")

# Built-in Rust / heuristic non-checkpoint opponents that may appear in training meta-payoffs
KNOWN_NON_CHECKPOINT_BOTS = frozenset(
    {
        "dfa_ref",
        "dfaref",
        "dfareferencebot",
        "dfa_reference_bot",
        "grandmaster",
        "gm",
        "greedybot",
        "greedy",
        "profarm",
        "farmallout",
        "fao",
        "nfm",
        "hfi",
        "nfi",
        "tfw",
        "cbm",
        "niv",
        "macro",
        "agro",
        "bfw",
        "bfs",
        "hiv",
    }
)

_NON_CKPT_ROLES = frozenset(
    {"bot", "fixed_bot", "anchor_bot", "builtin", "heuristic", "non_checkpoint", "rust_bot"}
)
_NON_CKPT_PATH_PREFIXES = ("bot:", "builtin:", "rust:", "rust_bot:", "mode:")


def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Union[str, Path], chunk_size: int = 1 << 20) -> str:
    """Compute streaming SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(Path(path), "rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def parse_ckpt_z_spec(raw: str) -> Tuple[str, str]:
    """
    Split optional `:z` strategy suffix (e.g. `foo/model.pt:farm` or `C:\\dir\\m.pt:rush`)
    without splitting on Windows drive colons.
    """
    s = str(raw).strip()
    z_role = ""
    if ":" in s:
        head, tail = s.rsplit(":", 1)
        if head and tail.strip().lower() in VALID_STRATEGY_Z:
            s = head
            z_role = tail.strip().lower()
    return s, z_role


def _is_numeric_weight_map(obj: Any) -> bool:
    if not isinstance(obj, Mapping) or not obj:
        return False
    return all(isinstance(k, str) and isinstance(v, (int, float)) and not isinstance(v, bool) for k, v in obj.items())


def _extract_weights_from_node(node: Any) -> Tuple[Optional[Dict[str, float]], Dict[str, Any]]:
    """Extract `{member: float}` and auxiliary solver metadata from a weights dict or wrapper."""
    if _is_numeric_weight_map(node):
        return {str(k): float(v) for k, v in node.items()}, {}
    if isinstance(node, Mapping) and _is_numeric_weight_map(node.get("weights")):
        w_map = {str(k): float(v) for k, v in node["weights"].items()}
        aux = {
            k: v
            for k, v in node.items()
            if k not in ("weights", "attacker_wr_vs_deploy", "expected_wr_vs_nash_pct", "ev_vs_nash", "bootstrap_ci")
            and isinstance(v, (str, int, float, bool))
        }
        return w_map, aux
    return None, {}


def _lookup_dotted(data: Mapping[str, Any], dotted_key: str) -> Any:
    cur: Any = data
    for part in dotted_key.split("."):
        if isinstance(cur, Mapping) and part in cur:
            cur = cur[part]
        else:
            return None
    return cur


def extract_mixture_weights(
    payoff_data: Mapping[str, Any],
    weights_key: str = "auto",
) -> Tuple[Dict[str, float], str, Dict[str, Any]]:
    """
    Extract raw mixture weights from a payoff JSON.

    Supports:
      - `weights_key="auto"`: prefers `deploy_minimax`, then `qre_weights` / `neural_only_qre` /
        `deploy_qre*`, then `nash_weights` / `h2h.nash.weights` / `exact_nash_lp`, then top-level `weights`.
      - `weights_key="deploy_minimax"`: extracts deploy_minimax weights.
      - `weights_key="nash_weights"` (or `"nash"`): extracts Nash weights (`nash_weights`, `h2h.nash.weights`,
        `meta.exact_nash_lp.weights`, etc.).
      - `weights_key="qre_weights"` (or `"qre"`): extracts QRE weights (`qre_weights`, `meta.qre`,
        `meta.neural_only_qre`, `meta.deploy_qre*`, or `h2h.nash` when solver is QRE).
      - Arbitrary dotted path (e.g. `"meta.neural_only_qre.weights"`, `"meta.deploy_qre_13_tau008"`).
    """
    meta = payoff_data.get("meta") if isinstance(payoff_data.get("meta"), Mapping) else {}
    h2h = payoff_data.get("h2h") if isinstance(payoff_data.get("h2h"), Mapping) else {}
    key = str(weights_key or "auto").strip()
    key_l = key.lower()

    def _candidates_deploy_minimax() -> List[Tuple[str, Any]]:
        return [
            ("deploy_minimax", meta.get("deploy_minimax")),
            ("deploy_minimax", payoff_data.get("deploy_minimax")),
        ]

    def _candidates_qre() -> List[Tuple[str, Any]]:
        cands: List[Tuple[str, Any]] = [
            ("qre_weights", payoff_data.get("qre_weights")),
            ("qre_weights", meta.get("qre_weights")),
            ("qre_weights", meta.get("qre")),
            ("qre_weights", payoff_data.get("qre")),
            ("neural_only_qre", meta.get("neural_only_qre")),
        ]
        # Match keys like deploy_qre_13_tau008 (prefer deploy_qre over train_meta_*qre)
        for mk in sorted(meta.keys()):
            mkl = str(mk).lower()
            if "deploy_qre" in mkl:
                cands.append((str(mk), meta.get(mk)))
        for mk in sorted(meta.keys()):
            mkl = str(mk).lower()
            if "qre" in mkl and mk not in ("qre_weights", "qre", "neural_only_qre") and "deploy_qre" not in mkl:
                cands.append((str(mk), meta.get(mk)))
        nash_b = h2h.get("nash")
        if isinstance(nash_b, Mapping) and "qre" in str(nash_b.get("solver", "")).lower():
            cands.append(("h2h.nash(qre)", nash_b))
        return cands

    def _candidates_nash() -> List[Tuple[str, Any]]:
        return [
            ("nash_weights", payoff_data.get("nash_weights")),
            ("nash_weights", meta.get("nash_weights")),
            ("nash_weights", h2h.get("nash")),
            ("exact_nash_lp", meta.get("exact_nash_lp")),
            ("nash_weights", payoff_data.get("nash")),
        ]

    candidates: List[Tuple[str, Any]] = []
    if key_l == "auto":
        candidates.extend(_candidates_deploy_minimax())
        candidates.extend(_candidates_qre())
        candidates.extend(_candidates_nash())
        candidates.append(("weights", payoff_data.get("weights")))
    elif key_l == "deploy_minimax":
        candidates.extend(_candidates_deploy_minimax())
    elif key_l in ("nash_weights", "nash"):
        candidates.extend(_candidates_nash())
    elif key_l in ("qre_weights", "qre"):
        candidates.extend(_candidates_qre())
    else:
        candidates.append((key, _lookup_dotted(payoff_data, key)))
        candidates.append((key, _lookup_dotted(meta, key)))
        candidates.append((key, _lookup_dotted(h2h, key)))

    for resolved_label, node in candidates:
        if node is None:
            continue
        w_map, aux = _extract_weights_from_node(node)
        if w_map is not None:
            for member, val in w_map.items():
                if not math.isfinite(val):
                    raise ValueError(f"Non-finite weight for member {member!r} under {resolved_label!r}: {val}")
                if val < 0.0:
                    raise ValueError(f"Negative weight for member {member!r} under {resolved_label!r}: {val}")
            return w_map, resolved_label, aux

    raise ValueError(
        f"Could not locate valid mixture weights for weights_key={weights_key!r}. "
        f"Top keys={sorted(payoff_data.keys())}, meta keys={sorted(meta.keys())}"
    )


def collect_checkpoint_paths(payoff_data: Mapping[str, Any]) -> Dict[str, str]:
    """Collect member -> raw checkpoint path mappings from all standard payoff JSON locations."""
    meta = payoff_data.get("meta") if isinstance(payoff_data.get("meta"), Mapping) else {}
    paths: Dict[str, str] = {}

    def _merge(src: Any) -> None:
        if isinstance(src, Mapping):
            for k, v in src.items():
                if v is not None and str(v).strip() and str(k) not in paths:
                    paths[str(k)] = str(v).strip()

    # Priority order: explicit checkpoint_paths -> meta.checkpoint_paths -> meta.paths -> paths -> checkpoints[]
    _merge(payoff_data.get("checkpoint_paths"))
    _merge(meta.get("checkpoint_paths"))
    _merge(meta.get("paths"))
    _merge(payoff_data.get("paths"))

    for entry in payoff_data.get("checkpoints") or []:
        if not isinstance(entry, Mapping):
            continue
        em = entry.get("meta") if isinstance(entry.get("meta"), Mapping) else {}
        lbl = em.get("label") or em.get("name") or entry.get("label") or entry.get("name")
        pth = em.get("path") or entry.get("path")
        if lbl and pth and str(lbl) not in paths:
            paths[str(lbl)] = str(pth).strip()
    return paths


def _collect_roles_and_entries(
    payoff_data: Mapping[str, Any],
) -> Tuple[Dict[str, str], Dict[str, Mapping[str, Any]]]:
    meta = payoff_data.get("meta") if isinstance(payoff_data.get("meta"), Mapping) else {}
    roles: Dict[str, str] = {}
    if isinstance(meta.get("roles"), Mapping):
        roles.update({str(k): str(v) for k, v in meta["roles"].items()})
    if isinstance(payoff_data.get("roles"), Mapping):
        roles.update({str(k): str(v) for k, v in payoff_data["roles"].items()})

    entries: Dict[str, Mapping[str, Any]] = {}
    for entry in payoff_data.get("checkpoints") or []:
        if not isinstance(entry, Mapping):
            continue
        em = entry.get("meta") if isinstance(entry.get("meta"), Mapping) else entry
        lbl = em.get("label") or em.get("name") or entry.get("label") or entry.get("name")
        if lbl:
            entries[str(lbl)] = em
    return roles, entries


def is_non_checkpoint_bot(
    name: str,
    *,
    path_raw: Optional[str] = None,
    role: Optional[str] = None,
    entry_meta: Optional[Mapping[str, Any]] = None,
) -> bool:
    """Return True if `name` represents a non-checkpoint bot (e.g. `dfa_ref`, `Grandmaster`, `bot:*`)."""
    nl = str(name).strip().lower()
    if nl in KNOWN_NON_CHECKPOINT_BOTS:
        return True
    if role and str(role).strip().lower() in _NON_CKPT_ROLES:
        return True
    if entry_meta is not None:
        if bool(entry_meta.get("is_bot", False)) or bool(entry_meta.get("non_checkpoint", False)):
            return True
        if str(entry_meta.get("kind", "")).strip().lower() in _NON_CKPT_ROLES:
            return True
        if entry_meta.get("is_checkpoint") is False:
            return True
    if path_raw is not None:
        pl = str(path_raw).strip().lower()
        if any(pl.startswith(pfx) for pfx in _NON_CKPT_PATH_PREFIXES):
            return True
    return False


def filter_and_renormalize_weights(
    raw_weights: Mapping[str, float],
    *,
    min_weight: float = 1e-4,
    paths_lookup: Mapping[str, str] = (),  # type: ignore[assignment]
    roles_lookup: Mapping[str, str] = (),  # type: ignore[assignment]
    entries_lookup: Mapping[str, Mapping[str, Any]] = (),  # type: ignore[assignment]
    emit_warnings: bool = True,
) -> Tuple[Dict[str, float], Dict[str, float], List[Dict[str, Any]], List[str], float]:
    """
    Exclude non-checkpoint bots, filter by `weight >= min_weight`, and renormalize to exact 1.000000000.

    Returns:
      `(norm_weights, active_raw_weights, excluded_members, warnings_list, weight_drift)`
    """
    if min_weight < 0.0 or not math.isfinite(min_weight):
        raise ValueError(f"min_weight must be finite and >= 0, got {min_weight}")

    p_map = dict(paths_lookup) if paths_lookup else {}
    r_map = dict(roles_lookup) if roles_lookup else {}
    e_map = dict(entries_lookup) if entries_lookup else {}

    active_raw: Dict[str, float] = {}
    excluded: List[Dict[str, Any]] = []
    warn_msgs: List[str] = []

    for name, w_val in raw_weights.items():
        w = float(w_val)
        if not math.isfinite(w) or w < 0.0:
            raise ValueError(f"Invalid weight for member {name!r}: {w}")
        if is_non_checkpoint_bot(
            name,
            path_raw=p_map.get(name),
            role=r_map.get(name),
            entry_meta=e_map.get(name),
        ):
            excluded.append({"name": str(name), "raw_weight": w, "reason": "non_checkpoint_bot"})
            if w > 0.0:
                msg = (
                    f"NON-CHECKPOINT BOT EXCLUDED: member '{name}' had positive mixture weight "
                    f"{w:.6f} ({100.0 * w:.2f}%) and was excluded from the deployable checkpoint bundle; "
                    f"remaining checkpoint weights will be renormalized to 1.0."
                )
                warn_msgs.append(msg)
                if emit_warnings:
                    warnings.warn(msg, UserWarning, stacklevel=2)
            continue

        if w <= 0.0 or w < float(min_weight):
            excluded.append({"name": str(name), "raw_weight": w, "reason": "below_min_weight"})
            continue
        active_raw[str(name)] = w

    if not active_raw:
        raise ValueError(
            f"No active checkpoint members remain after excluding non-checkpoint bots and "
            f"filtering weights < min_weight={min_weight}."
        )

    total_raw = math.fsum(active_raw.values())
    if total_raw <= 0.0 or not math.isfinite(total_raw):
        raise ValueError(f"Invalid active weight sum: {total_raw}")

    # Deterministic order: descending weight, then lexicographical name
    ordered_names = sorted(active_raw.keys(), key=lambda n: (-active_raw[n], n))
    exact_norm = {n: active_raw[n] / total_raw for n in ordered_names}

    # Round to 9 decimals and absorb any tiny rounding residual onto the largest-weight member
    rounded = {n: round(exact_norm[n], WEIGHT_ROUND_DIGITS) for n in ordered_names}
    residual = round(1.0 - math.fsum(rounded.values()), WEIGHT_ROUND_DIGITS)
    if residual != 0.0:
        lead = ordered_names[0]
        rounded[lead] = round(rounded[lead] + residual, WEIGHT_ROUND_DIGITS)

    weight_sum = math.fsum(rounded.values())
    drift = abs(weight_sum - 1.0)
    if drift >= WEIGHT_DRIFT_TOL:
        raise ValueError(
            f"Renormalized weights failed exact sum check: sum={weight_sum:.12f}, "
            f"drift={drift:.3e} >= {WEIGHT_DRIFT_TOL:.1e}"
        )

    ordered_raw = {n: active_raw[n] for n in ordered_names}
    return rounded, ordered_raw, excluded, warn_msgs, drift


def resolve_checkpoint_path(
    name: str,
    paths_lookup: Mapping[str, str],
    *,
    payoff_dir: Path,
    ckpt_dir: Optional[Path] = None,
    repo_root: Path = REPO_ROOT,
) -> Tuple[Path, str]:
    """
    Resolve a checkpoint member's `.pt` file path from `paths_lookup` and/or `--ckpt-dir`.
    Returns `(resolved_abs_path, path_strategy_z)`.
    """
    searched: List[str] = []
    raw_spec = paths_lookup.get(name, "")
    raw_clean, path_z = parse_ckpt_z_spec(raw_spec) if raw_spec else ("", "")

    candidates: List[Path] = []
    if raw_clean:
        norm = raw_clean.replace("\\", "/")
        p_norm = Path(norm)
        if p_norm.is_absolute():
            candidates.append(p_norm)
        else:
            candidates.append(Path.cwd() / norm)
            candidates.append(repo_root / norm)
            candidates.append(payoff_dir / norm)
        # Also test raw native string directly
        p_raw = Path(raw_clean)
        if p_raw not in candidates:
            candidates.append(p_raw)
        if ckpt_dir is not None:
            candidates.append(ckpt_dir / norm)
            candidates.append(ckpt_dir / p_norm.name)

    if ckpt_dir is not None:
        candidates.extend(
            [
                ckpt_dir / f"{name}.pt",
                ckpt_dir / name / "latest.pt",
                ckpt_dir / name / "spatial_latest.pt",
            ]
        )

    seen_keys = set()
    for cand in candidates:
        cand_str = str(cand)
        if cand_str in seen_keys:
            continue
        seen_keys.add(cand_str)
        searched.append(cand_str)
        if cand.exists() and cand.is_file():
            return cand.resolve(), path_z

    raise FileNotFoundError(
        f"Checkpoint file not found for active member '{name}' "
        f"(raw_path={raw_spec!r}, ckpt_dir={str(ckpt_dir) if ckpt_dir else None!r}). "
        f"Searched: {searched}"
    )


def _format_portable_path(abs_path: Path, repo_root: Path = REPO_ROOT) -> str:
    """Format checkpoint path as repo-relative POSIX string if inside repo_root, else absolute POSIX string."""
    try:
        rel = abs_path.resolve().relative_to(repo_root.resolve())
        return rel.as_posix()
    except ValueError:
        return abs_path.resolve().as_posix()


def inspect_checkpoint_cpu(
    ckpt_path: Path,
    *,
    fallback_name: str = "",
    path_strategy_z: str = "",
) -> Dict[str, Any]:
    """
    Read SHA-256 and lightweight V5 checkpoint metadata strictly on CPU (`map_location="cpu"`).
    """
    abs_p = ckpt_path.resolve()
    digest = sha256_file(abs_p)
    size_bytes = int(abs_p.stat().st_size)

    ckpt = torch.load(str(abs_p), map_location="cpu", weights_only=False)
    if not isinstance(ckpt, Mapping):
        raise ValueError(f"Checkpoint {abs_p} did not deserialize to a mapping/state_dict (got {type(ckpt).__name__})")

    state_dict = ckpt["model"] if "model" in ckpt and isinstance(ckpt["model"], Mapping) else ckpt

    z_dim = int(ckpt.get("z_dim", 4))
    enc_w = state_dict.get("enc.0.weight")
    if enc_w is not None and hasattr(enc_w, "shape") and len(enc_w.shape) == 2:
        hidden = int(ckpt.get("hidden", int(enc_w.shape[0])))
        in_dim = int(enc_w.shape[1])
        obs_dim = int(ckpt.get("obs_dim", in_dim - z_dim))
        if obs_dim + z_dim != in_dim:
            obs_dim = in_dim - z_dim
    else:
        hidden = int(ckpt.get("hidden", 512))
        obs_dim = int(ckpt.get("obs_dim", 0))

    gru_w = state_dict.get("gru.weight_hh_l0")
    gru_dim = int(ckpt.get("gru_dim", int(gru_w.shape[1]) if gru_w is not None else 384))

    actor_w = state_dict.get("actor_type.weight")
    num_types = int(ckpt.get("num_types", int(actor_w.shape[0]) if actor_w is not None else 52))

    if "spatial_arch" in ckpt:
        spatial_arch = str(ckpt["spatial_arch"])
    elif "oracle_static_mlp.0.weight" in state_dict:
        spatial_arch = "oracle_ptr"
    else:
        spatial_arch = "resunet_micro"

    place_q_w = state_dict.get("place_q.weight")
    ptr_dim = int(ckpt.get("ptr_dim", int(place_q_w.shape[0]) // 3 if place_q_w is not None else 64))

    oracle_w = state_dict.get("oracle_static_mlp.0.weight")
    oracle_feat_dim = int(
        ckpt.get("oracle_feat_dim", int(oracle_w.shape[1]) - 16 if oracle_w is not None else 17)
    )
    spatial_feat_dim = int(ckpt.get("spatial_feat_dim", 11))

    # Support R14/R15 cand_map_summary_dim / map_summary_dim metadata or weight shape inference
    if ckpt.get("cand_map_summary_dim") is not None:
        cand_map_summary_dim = int(ckpt["cand_map_summary_dim"])
    elif ckpt.get("map_summary_dim") is not None:
        cand_map_summary_dim = int(ckpt["map_summary_dim"])
    elif "actor_map_res.fc1.weight" in state_dict and hasattr(state_dict["actor_map_res.fc1.weight"], "shape"):
        cand_map_summary_dim = int(state_dict["actor_map_res.fc1.weight"].shape[1])
    elif "actor_map_res.fc2.weight" in state_dict and hasattr(state_dict["actor_map_res.fc2.weight"], "shape"):
        cand_map_summary_dim = int(state_dict["actor_map_res.fc2.weight"].shape[1])
    elif "actor_map_proj.weight" in state_dict and hasattr(state_dict["actor_map_proj.weight"], "shape"):
        cand_map_summary_dim = int(state_dict["actor_map_proj.weight"].shape[1])
    else:
        cand_map_summary_dim = 0

    sim_hash = str(ckpt.get("sim_hash", "") or "")
    sim_physics_version = str(
        ckpt.get("sim_physics_version") or ckpt.get("SIM_PHYSICS_VERSION") or ""
    )
    v5_mask_version = str(
        ckpt.get("v5_mask_version") or ckpt.get("V5_MASK_VERSION") or ckpt.get("mask_version") or ""
    )
    has_ep_locked = bool(ckpt.get("has_ep_locked_feature", False)) or (obs_dim == 1103)
    eff_z = path_strategy_z or str(ckpt.get("strategy_z", "") or "")
    update = int(ckpt.get("update", -1))
    tag = str(ckpt.get("tag") or ckpt.get("run_name") or fallback_name or abs_p.stem)

    return {
        "sha256": digest,
        "size_bytes": size_bytes,
        "arch": str(ckpt.get("arch", "v5_dfa_gru")),
        "spatial_arch": spatial_arch,
        "obs_dim": obs_dim,
        "has_ep_locked_feature": has_ep_locked,
        "num_types": num_types,
        "z_dim": z_dim,
        "strategy_z": eff_z,
        "hidden": hidden,
        "gru_dim": gru_dim,
        "ptr_dim": ptr_dim,
        "oracle_feat_dim": oracle_feat_dim,
        "spatial_feat_dim": spatial_feat_dim,
        "cand_map_summary_dim": cand_map_summary_dim,
        "map_summary_dim": cand_map_summary_dim,
        "sim_hash": sim_hash,
        "sim_physics_version": sim_physics_version,
        "v5_mask_version": v5_mask_version,
        "SIM_PHYSICS_VERSION": sim_physics_version,
        "V5_MASK_VERSION": v5_mask_version,
        "disable_reserve": bool(ckpt.get("disable_reserve", True)),
        "wait1_only": bool(ckpt.get("wait1_only", False)),
        "forbid_farm": bool(ckpt.get("forbid_farm", False)),
        "sim2real": bool(ckpt.get("sim2real", True)),
        "update": update,
        "tag": tag,
    }


def validate_members_compatibility(
    members: Sequence[Mapping[str, Any]],
    *,
    allow_version_mismatch: bool = False,
    strict_sim_hash: bool = False,
    payoff_env: Optional[Mapping[str, Any]] = None,
    emit_warnings: bool = True,
) -> Tuple[Dict[str, Any], List[str]]:
    """
    Validate cross-member compatibility (`SIM_PHYSICS_VERSION`, `V5_MASK_VERSION`, `sim_hash`,
    `obs_dim`, `cand_map_summary_dim`, `spatial_arch`).
    """
    if not members:
        raise ValueError("Cannot validate an empty member list.")

    warn_msgs: List[str] = []

    def _warn(msg: str) -> None:
        warn_msgs.append(msg)
        if emit_warnings:
            warnings.warn(msg, UserWarning, stacklevel=3)

    phys_by_member = {str(m["name"]): str(m.get("sim_physics_version", "") or "") for m in members}
    mask_by_member = {str(m["name"]): str(m.get("v5_mask_version", "") or "") for m in members}
    hash_by_member = {str(m["name"]): str(m.get("sim_hash", "") or "") for m in members}
    map_sum_by_member = {str(m["name"]): int(m.get("cand_map_summary_dim", 0)) for m in members}
    obs_by_member = {str(m["name"]): int(m.get("obs_dim", 0)) for m in members}
    arch_by_member = {str(m["name"]): str(m.get("spatial_arch", "")) for m in members}

    uniq_phys = sorted(set(phys_by_member.values()))
    uniq_mask = sorted(set(mask_by_member.values()))
    uniq_hashes = sorted(h for h in set(hash_by_member.values()) if h)
    uniq_map_sum = sorted(set(map_sum_by_member.values()))
    uniq_obs = sorted(set(obs_by_member.values()))

    # 1. SIM_PHYSICS_VERSION check (must be present & identical across all members)
    missing_phys = [n for n, v in phys_by_member.items() if not v]
    uniform_phys = (len(uniq_phys) == 1) and (uniq_phys[0] != "")
    if not uniform_phys:
        detail = ", ".join(f"{n}={v or '<missing>'}" for n, v in phys_by_member.items())
        msg = f"SIM_PHYSICS_VERSION mismatch/missing across deploy bundle members: {detail}"
        if allow_version_mismatch:
            _warn(msg)
        else:
            raise ValueError(msg)

    # 2. V5_MASK_VERSION check (must be present & identical across all members)
    missing_mask = [n for n, v in mask_by_member.items() if not v]
    uniform_mask = (len(uniq_mask) == 1) and (uniq_mask[0] != "")
    if not uniform_mask:
        detail = ", ".join(f"{n}={v or '<missing>'}" for n, v in mask_by_member.items())
        msg = f"V5_MASK_VERSION mismatch/missing across deploy bundle members: {detail}"
        if allow_version_mismatch:
            _warn(msg)
        else:
            raise ValueError(msg)

    # 3. Check payoff JSON mask_version consistency if present
    payoff_mask = str((payoff_env or {}).get("mask_version", "") or "")
    payoff_hash = str((payoff_env or {}).get("sim_hash", "") or "")
    if payoff_mask and uniform_mask and payoff_mask != uniq_mask[0]:
        msg = (
            f"Payoff JSON mask_version ({payoff_mask!r}) differs from checkpoint "
            f"V5_MASK_VERSION ({uniq_mask[0]!r})."
        )
        if allow_version_mismatch:
            _warn(msg)
        else:
            raise ValueError(msg)

    # 4. sim_hash check (informational warning by default; hard error with --strict-sim-hash)
    missing_hash = [n for n, v in hash_by_member.items() if not v]
    uniform_hash = (len(uniq_hashes) == 1) and (len(missing_hash) == 0)
    if not uniform_hash:
        detail = ", ".join(f"{n}={(v[:12] if v else '<missing>')}" for n, v in hash_by_member.items())
        msg = (
            f"sim_hash differs/missing across deploy bundle members ({detail}); "
            f"SIM_PHYSICS_VERSION and V5_MASK_VERSION compatibility checked separately."
        )
        if strict_sim_hash:
            raise ValueError(msg)
        _warn(msg)
    elif payoff_hash and uniq_hashes[0] != payoff_hash:
        msg = (
            f"Checkpoint sim_hash ({uniq_hashes[0][:12]}) differs from payoff JSON "
            f"env.sim_hash ({payoff_hash[:12]})."
        )
        if strict_sim_hash:
            raise ValueError(msg)
        _warn(msg)

    # 5. obs_dim / cand_map_summary_dim / spatial_arch sanity checks
    bad_obs = {n: d for n, d in obs_by_member.items() if d < 1030}
    if bad_obs:
        raise ValueError(f"Invalid V5 obs_dim (<1030) in bundle members: {bad_obs}")
    if len(uniq_obs) > 1:
        _warn(f"Mixed obs_dim across members (supported by V5LiveAgent/R14 eval): {obs_by_member}")

    uniform_map_sum = len(uniq_map_sum) == 1
    if not uniform_map_sum:
        _warn(f"Mixed cand_map_summary_dim across members: {map_sum_by_member}")

    non_oracle = {n: a for n, a in arch_by_member.items() if a != "oracle_ptr"}
    if non_oracle:
        _warn(
            f"Non-oracle_ptr members present ({non_oracle}); btdb_live V5LiveAgent requires spatial_arch='oracle_ptr'."
        )

    env_summary: Dict[str, Any] = {
        "sim_physics_version": uniq_phys[0] if uniform_phys else None,
        "v5_mask_version": uniq_mask[0] if uniform_mask else None,
        "SIM_PHYSICS_VERSION": uniq_phys[0] if uniform_phys else None,
        "V5_MASK_VERSION": uniq_mask[0] if uniform_mask else None,
        "mask_version": uniq_mask[0] if uniform_mask else None,
        "sim_hash": uniq_hashes[0] if uniform_hash else None,
        "sim_hashes": hash_by_member,
        "unique_sim_hashes": uniq_hashes,
        "uniform_sim_physics_version": uniform_phys,
        "uniform_v5_mask_version": uniform_mask,
        "uniform_sim_hash": uniform_hash,
        "missing_sim_physics_version": missing_phys,
        "missing_v5_mask_version": missing_mask,
        "cand_map_summary_dim": uniq_map_sum[0] if uniform_map_sum else None,
        "cand_map_summary_dims": map_sum_by_member,
        "map_summary_dim": uniq_map_sum[0] if uniform_map_sum else None,
        "map_summary_dims": map_sum_by_member,
        "uniform_cand_map_summary_dim": uniform_map_sum,
        "obs_dims": obs_by_member,
        "payoff_env_sim_hash": payoff_hash or None,
        "payoff_env_mask_version": payoff_mask or None,
    }
    return env_summary, warn_msgs


def _load_scorecard_attachment(scorecard_path: Path, repo_root: Path = REPO_ROOT) -> Dict[str, Any]:
    abs_p = scorecard_path.resolve()
    if not abs_p.exists() or not abs_p.is_file():
        raise FileNotFoundError(f"Scorecard JSON not found: {scorecard_path}")
    raw_bytes = abs_p.read_bytes()
    data = json.loads(raw_bytes.decode("utf-8"))
    summary: Dict[str, Any] = {
        "path": _format_portable_path(abs_p, repo_root=repo_root),
        "sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "size_bytes": len(raw_bytes),
    }
    if isinstance(data, Mapping):
        if "timestamp_utc" in data:
            summary["timestamp_utc"] = data["timestamp_utc"]
        if "schema" in data:
            summary["schema"] = data["schema"]
        if "suites" in data:
            summary["suites"] = data["suites"]
        if len(raw_bytes) <= 65536:
            summary["data"] = data
        else:
            summary["top_keys"] = sorted(data.keys())
            if isinstance(data.get("summary"), Mapping):
                summary["summary"] = data["summary"]
    return summary


def verify_bundle_load_cpu(
    bundle_path: Union[str, Path],
    *,
    map_slug: str = "offside",
) -> Dict[str, Any]:
    """
    Instantiate `btdb_live.v5_adapter.V5LiveAgent` on CPU from `bundle_path` and run a 1-tick
    synthetic forward pass for EVERY member in the bundle to prove live-play readiness.
    """
    from btdb_live.config import V5_NUM_TYPES, V5_OBS_DIM, load_specs
    from btdb_live.map_loader import load_map_profile
    from btdb_live.state_tracker import LiveStateTracker
    from btdb_live.v5_adapter import V5LiveAgent
    from btdb_live.vision import DetectedBloon

    bp = Path(bundle_path).resolve()
    bundle_data = json.loads(bp.read_text(encoding="utf-8"))
    expected_weights = dict(bundle_data.get("weights") or {})

    t0 = time.perf_counter()
    specs = load_specs()
    mprof = load_map_profile(map_slug, legacy_offside=False)
    agent = V5LiveAgent(
        ensemble_json=bp,
        map_slug=map_slug,
        device="cpu",
        deterministic=True,
        seed=0,
        specs=specs,
    )
    load_ms = (time.perf_counter() - t0) * 1000.0

    if agent.device.type != "cpu":
        raise RuntimeError(f"Expected CPU device for verification, got {agent.device}")

    loaded_names = list(agent.member_names)
    if expected_weights and set(loaded_names) != set(expected_weights.keys()):
        raise AssertionError(
            f"V5LiveAgent loaded members {loaded_names} != bundle weights {sorted(expected_weights.keys())}"
        )
    weight_sum = float(np.sum(agent.member_weights))
    if abs(weight_sum - 1.0) >= WEIGHT_DRIFT_TOL:
        raise AssertionError(f"V5LiveAgent member_weights sum={weight_sum} drifted >= {WEIGHT_DRIFT_TOL}")
    for m_idx, mem in enumerate(agent.members):
        if mem.name in expected_weights:
            diff = abs(float(agent.member_weights[m_idx]) - float(expected_weights[mem.name]))
            if diff >= WEIGHT_DRIFT_TOL:
                raise AssertionError(
                    f"Weight mismatch for member '{mem.name}': V5LiveAgent={agent.member_weights[m_idx]} "
                    f"vs bundle={expected_weights[mem.name]}"
                )

    per_member: Dict[str, Any] = {}
    for idx, mem in enumerate(agent.members):
        # Verify strictly CPU parameters
        non_cpu = [p.device.type for p in mem.model.parameters() if p.device.type != "cpu"]
        if non_cpu:
            raise RuntimeError(f"Member '{mem.name}' has non-CPU parameters: {set(non_cpu)}")

        # Fresh synthetic R6 live state for each member
        tracker = LiveStateTracker(specs, practice_mode=False, old_school=False, map_profile=mprof)
        tracker.round_num = 6
        tracker.pregame_remaining_s = 0.0
        tracker.time_s = 45.0
        tracker.round_start_time_s = 40.0
        tracker.cash = 1400.0
        tracker.eco = 350.0
        tracker.lives_p0 = 150
        tracker.lives_p1 = 150

        agent.active_idx = idx
        agent.hx = mem.model.init_hidden(1, device=agent.device, dtype=torch.float32)
        agent.hc = mem.model.init_critic_hidden(1, device=agent.device, dtype=torch.float32)
        agent.wait_ticks_rem = 0
        agent.reserved_intent = None

        synth_bloons = [DetectedBloon(200.0, 200.0, 0.25, 4, 2, 3.0, 2700.0)]
        t_step0 = time.perf_counter()
        decoded, obs_np, tmask = agent.step_live(
            tracker,
            self_ai_bloons=synth_bloons,
            map_profile=mprof,
            respect_wait_cadence=False,
            deterministic=True,
        )
        step_ms = (time.perf_counter() - t_step0) * 1000.0

        if obs_np.shape != (V5_OBS_DIM,) or not bool(np.all(np.isfinite(obs_np))):
            raise AssertionError(f"Member '{mem.name}' produced invalid obs shape={obs_np.shape}")
        if not (0 <= decoded.act_type < V5_NUM_TYPES):
            raise AssertionError(f"Member '{mem.name}' decoded out-of-range act_type={decoded.act_type}")
        if not bool(tmask[decoded.act_type]):
            raise AssertionError(
                f"Member '{mem.name}' decoded illegal action {decoded.act_name} (act_type={decoded.act_type})"
            )
        if not (math.isfinite(decoded.value_est) and 0.0 <= decoded.value_est <= 1.0):
            raise AssertionError(f"Member '{mem.name}' produced invalid value_est={decoded.value_est}")
        if agent.hx is None or not bool(torch.all(torch.isfinite(agent.hx))):
            raise AssertionError(f"Member '{mem.name}' produced non-finite GRU hidden state")

        per_member[mem.name] = {
            "ok": True,
            "obs_dim": int(mem.obs_dim),
            "has_ep_locked_feature": bool(mem.has_ep_locked_feature),
            "act_type": int(decoded.act_type),
            "act_name": str(decoded.act_name),
            "action_short": decoded.format_short(),
            "value_est": round(float(decoded.value_est), 6),
            "hx_norm": round(float(agent.hx.norm().item()), 6),
            "latency_ms": round(float(step_ms), 2),
        }

    return {
        "verified_load_cpu": True,
        "device": "cpu",
        "map_slug": agent.map_slug,
        "num_members_verified": len(per_member),
        "all_members_passed": all(v["ok"] for v in per_member.values()),
        "load_ms": round(float(load_ms), 2),
        "members": per_member,
    }


def export_deploy_bundle(
    payoff_json: Union[str, Path],
    out_path: Union[str, Path],
    *,
    min_weight: float = 1e-4,
    weights_key: str = "auto",
    ckpt_dir: Optional[Union[str, Path]] = None,
    scorecard_json: Optional[Union[str, Path]] = None,
    verify_load_cpu: bool = False,
    map_slug: str = "offside",
    allow_version_mismatch: bool = False,
    strict_sim_hash: bool = False,
    repo_root: Path = REPO_ROOT,
    emit_warnings: bool = True,
) -> Dict[str, Any]:
    """
    Build, validate, optionally CPU-verify, and atomically write a production `deploy_bundle.json`.
    """
    pj = Path(payoff_json)
    if not pj.exists():
        pj_repo = repo_root / pj
        if pj_repo.exists():
            pj = pj_repo
        else:
            raise FileNotFoundError(f"Payoff JSON not found: {payoff_json}")
    pj = pj.resolve()
    payoff_data = json.loads(pj.read_text(encoding="utf-8"))
    if not isinstance(payoff_data, Mapping):
        raise ValueError(f"Payoff JSON must be a JSON object, got {type(payoff_data).__name__}")

    raw_weights, resolved_weights_key, solver_aux = extract_mixture_weights(payoff_data, weights_key=weights_key)
    paths_lookup = collect_checkpoint_paths(payoff_data)
    roles_lookup, entries_lookup = _collect_roles_and_entries(payoff_data)

    norm_weights, active_raw, excluded_members, filter_warnings, weight_drift = filter_and_renormalize_weights(
        raw_weights,
        min_weight=min_weight,
        paths_lookup=paths_lookup,
        roles_lookup=roles_lookup,
        entries_lookup=entries_lookup,
        emit_warnings=emit_warnings,
    )

    ckpt_dir_path = Path(ckpt_dir).resolve() if ckpt_dir else None
    member_records: List[Dict[str, Any]] = []
    bundle_paths: Dict[str, str] = {}

    for name, weight in norm_weights.items():
        abs_ckpt, path_z = resolve_checkpoint_path(
            name,
            paths_lookup,
            payoff_dir=pj.parent,
            ckpt_dir=ckpt_dir_path,
            repo_root=repo_root,
        )
        ckpt_meta = inspect_checkpoint_cpu(abs_ckpt, fallback_name=name, path_strategy_z=path_z)
        portable_path = _format_portable_path(abs_ckpt, repo_root=repo_root)
        bundle_paths[name] = portable_path
        member_records.append(
            {
                "name": name,
                "weight": weight,
                "weight_pct": round(100.0 * weight, 4),
                "raw_weight": active_raw[name],
                "path": portable_path,
                "abs_path": abs_ckpt.as_posix(),
                **ckpt_meta,
            }
        )

    payoff_env = payoff_data.get("env") if isinstance(payoff_data.get("env"), Mapping) else {}
    env_summary, compat_warnings = validate_members_compatibility(
        member_records,
        allow_version_mismatch=allow_version_mismatch,
        strict_sim_hash=strict_sim_hash,
        payoff_env=payoff_env,
        emit_warnings=emit_warnings,
    )
    all_warnings = list(filter_warnings) + list(compat_warnings)

    w_arr = np.asarray([m["weight"] for m in member_records], dtype=np.float64)
    eff_support = float(1.0 / np.sum(np.square(w_arr)))
    weights_sum = float(math.fsum(norm_weights.values()))

    # Preserve informative deploy_minimax metadata if present in the source payoff JSON
    source_meta = payoff_data.get("meta") if isinstance(payoff_data.get("meta"), Mapping) else {}
    source_dm = (
        source_meta.get("deploy_minimax")
        if isinstance(source_meta.get("deploy_minimax"), Mapping)
        else (payoff_data.get("deploy_minimax") if isinstance(payoff_data.get("deploy_minimax"), Mapping) else {})
    )

    dm_block: Dict[str, Any] = {
        "solver": str(solver_aux.get("solver") or source_dm.get("solver") or resolved_weights_key),
        "eff_support": round(eff_support, 6),
        "weights": dict(norm_weights),
    }
    for carry_k in ("minimax_attacker_wr", "minimax_attacker_wr_pct", "worst_attacker_name"):
        if carry_k in source_dm and resolved_weights_key == "deploy_minimax":
            dm_block[carry_k] = source_dm[carry_k]

    bundle: Dict[str, Any] = {
        "schema": BUNDLE_SCHEMA,
        "created_utc": _utc_now(),
        "source_payoff_json": _format_portable_path(pj, repo_root=repo_root),
        "source_payoff_sha256": sha256_file(pj),
        "source_weights_key": resolved_weights_key,
        "min_weight": float(min_weight),
        "weights_sum": round(weights_sum, WEIGHT_ROUND_DIGITS),
        "weight_drift": float(weight_drift),
        "eff_support": round(eff_support, 6),
        "num_active_members": len(member_records),
        "env": env_summary,
        "weights": dict(norm_weights),
        "paths": dict(bundle_paths),
        "members": member_records,
        "excluded_members": excluded_members,
        "warnings": all_warnings,
        # Exact compatibility blocks for BOTH btdb_live/v5_adapter.py AND scripts/eval_r14_multimap_suite.py
        "meta": {
            "view": "deploy_minimax",
            "source_weights_key": resolved_weights_key,
            "sim_physics_version": env_summary["sim_physics_version"],
            "v5_mask_version": env_summary["v5_mask_version"],
            "mask_version": env_summary["v5_mask_version"],
            "sim_hash": env_summary["sim_hash"],
            "paths": dict(bundle_paths),
            "deploy_minimax": dm_block,
        },
        "checkpoints": [
            {
                "meta": {
                    "label": m["name"],
                    "path": m["path"],
                    "sha256": m["sha256"],
                    "obs_dim": m["obs_dim"],
                    "sim_hash": m["sim_hash"],
                    "sim_physics_version": m["sim_physics_version"],
                    "v5_mask_version": m["v5_mask_version"],
                    "cand_map_summary_dim": m["cand_map_summary_dim"],
                    "z_dim": m["z_dim"],
                    "strategy_z": m["strategy_z"],
                    "update": m["update"],
                    "tag": m["tag"],
                }
            }
            for m in member_records
        ],
        "h2h": {
            "nash": {
                "solver": dm_block["solver"],
                "eff_support": round(eff_support, 6),
                "weights": dict(norm_weights),
            }
        },
        "verification": {"verified_load_cpu": False},
    }

    if scorecard_json:
        bundle["scorecard"] = _load_scorecard_attachment(Path(scorecard_json), repo_root=repo_root)

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_name(out_p.name + ".tmp")

    try:
        tmp_p.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
        if verify_load_cpu:
            verif = verify_bundle_load_cpu(tmp_p, map_slug=map_slug)
            bundle["verification"] = verif
            tmp_p.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
        os.replace(str(tmp_p), str(out_p))
    except Exception:
        if tmp_p.exists():
            try:
                tmp_p.unlink()
            except OSError:
                pass
        raise

    return bundle


def export_single_ckpt_bundle(
    ckpt_path: Union[str, Path],
    out_path: Union[str, Path],
    *,
    member_name: Optional[str] = None,
    scorecard_json: Optional[Union[str, Path]] = None,
    verify_load_cpu: bool = False,
    map_slug: str = "offside",
    allow_version_mismatch: bool = False,
    strict_sim_hash: bool = False,
    repo_root: Path = REPO_ROOT,
    emit_warnings: bool = True,
) -> Dict[str, Any]:
    """
    Build, validate, optionally CPU-verify, and atomically write a 1-member `v5_deploy_bundle_v1`
    directly from a single `.pt` checkpoint (e.g. `r14_s1_gen.pt` or `r15_s1_gen.pt`).
    """
    raw_clean, path_z = parse_ckpt_z_spec(str(ckpt_path))
    p_cand = Path(raw_clean)
    if not p_cand.exists():
        p_repo = repo_root / raw_clean.replace("\\", "/")
        if p_repo.exists():
            p_cand = p_repo
        else:
            raise FileNotFoundError(f"Checkpoint file not found: {ckpt_path}")
    if not p_cand.is_file():
        raise FileNotFoundError(f"Checkpoint path is not a file: {p_cand}")
    abs_ckpt = p_cand.resolve()

    ckpt_meta = inspect_checkpoint_cpu(abs_ckpt, fallback_name=abs_ckpt.stem, path_strategy_z=path_z)
    if member_name and str(member_name).strip():
        resolved_name = str(member_name).strip()
    elif abs_ckpt.stem.lower() not in ("latest", "spatial_latest", "best", "final", "model"):
        resolved_name = abs_ckpt.stem
    else:
        resolved_name = str(ckpt_meta.get("tag") or abs_ckpt.parent.name or abs_ckpt.stem)

    portable_path = _format_portable_path(abs_ckpt, repo_root=repo_root)
    member_record: Dict[str, Any] = {
        "name": resolved_name,
        "weight": 1.0,
        "weight_pct": 100.0,
        "raw_weight": 1.0,
        "path": portable_path,
        "abs_path": abs_ckpt.as_posix(),
        **ckpt_meta,
    }

    env_summary, compat_warnings = validate_members_compatibility(
        [member_record],
        allow_version_mismatch=allow_version_mismatch,
        strict_sim_hash=strict_sim_hash,
        payoff_env=None,
        emit_warnings=emit_warnings,
    )

    norm_weights = {resolved_name: 1.0}
    bundle_paths = {resolved_name: portable_path}
    dm_block: Dict[str, Any] = {
        "solver": "single_ckpt",
        "eff_support": 1.0,
        "weights": dict(norm_weights),
    }

    bundle: Dict[str, Any] = {
        "schema": BUNDLE_SCHEMA,
        "created_utc": _utc_now(),
        "source_ckpt": portable_path,
        "source_ckpt_sha256": ckpt_meta["sha256"],
        "source_weights_key": "single_ckpt",
        "min_weight": 1.0,
        "weights_sum": 1.0,
        "weight_drift": 0.0,
        "eff_support": 1.0,
        "num_active_members": 1,
        "env": env_summary,
        "weights": dict(norm_weights),
        "paths": dict(bundle_paths),
        "members": [member_record],
        "excluded_members": [],
        "warnings": list(compat_warnings),
        "meta": {
            "view": "deploy_minimax",
            "source_weights_key": "single_ckpt",
            "sim_physics_version": env_summary["sim_physics_version"],
            "v5_mask_version": env_summary["v5_mask_version"],
            "mask_version": env_summary["v5_mask_version"],
            "sim_hash": env_summary["sim_hash"],
            "map_summary_dim": env_summary["map_summary_dim"],
            "paths": dict(bundle_paths),
            "deploy_minimax": dm_block,
        },
        "checkpoints": [
            {
                "meta": {
                    "label": member_record["name"],
                    "path": member_record["path"],
                    "sha256": member_record["sha256"],
                    "obs_dim": member_record["obs_dim"],
                    "sim_hash": member_record["sim_hash"],
                    "sim_physics_version": member_record["sim_physics_version"],
                    "v5_mask_version": member_record["v5_mask_version"],
                    "cand_map_summary_dim": member_record["cand_map_summary_dim"],
                    "map_summary_dim": member_record["map_summary_dim"],
                    "z_dim": member_record["z_dim"],
                    "strategy_z": member_record["strategy_z"],
                    "update": member_record["update"],
                    "tag": member_record["tag"],
                }
            }
        ],
        "h2h": {
            "nash": {
                "solver": "single_ckpt",
                "eff_support": 1.0,
                "weights": dict(norm_weights),
            }
        },
        "verification": {"verified_load_cpu": False},
    }

    if scorecard_json:
        bundle["scorecard"] = _load_scorecard_attachment(Path(scorecard_json), repo_root=repo_root)

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_name(out_p.name + ".tmp")

    try:
        tmp_p.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
        if verify_load_cpu:
            verif = verify_bundle_load_cpu(tmp_p, map_slug=map_slug)
            bundle["verification"] = verif
            tmp_p.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
        os.replace(str(tmp_p), str(out_p))
    except Exception:
        if tmp_p.exists():
            try:
                tmp_p.unlink()
            except OSError:
                pass
        raise

    return bundle


def _load_and_validate_route_bundle(
    bundle_path: Union[str, Path],
    *,
    route_name: str,
    route_label: str,
    allow_version_mismatch: bool = False,
    strict_sim_hash: bool = False,
    repo_root: Path = REPO_ROOT,
    emit_warnings: bool = True,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[str]]:
    """Load, validate, and normalize a single route bundle for `export_deploy_router`."""
    bp = Path(bundle_path)
    if not bp.exists():
        bp_repo = repo_root / str(bundle_path).replace("\\", "/")
        if bp_repo.exists():
            bp = bp_repo
        else:
            raise FileNotFoundError(f"Route '{route_name}' bundle JSON not found: {bundle_path}")
    bp = bp.resolve()
    raw = json.loads(bp.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"Route '{route_name}' bundle must be a JSON object: {bp}")

    bundle_sha = sha256_file(bp)
    bundle_schema = str(raw.get("schema") or "")
    if bundle_schema == BUNDLE_SCHEMA and _is_numeric_weight_map(raw.get("weights")):
        raw_weights = {str(k): float(v) for k, v in raw["weights"].items()}
        resolved_wkey = str(raw.get("source_weights_key") or "weights")
    else:
        raw_weights, resolved_wkey, _ = extract_mixture_weights(raw, weights_key="auto")

    paths_lookup = collect_checkpoint_paths(raw)
    existing_members_by_name: Dict[str, Mapping[str, Any]] = {}
    for entry in raw.get("members") or []:
        if isinstance(entry, Mapping) and entry.get("name"):
            m_name = str(entry["name"])
            existing_members_by_name[m_name] = entry
            if m_name not in paths_lookup:
                pth = entry.get("path") or entry.get("abs_path")
                if pth:
                    paths_lookup[m_name] = str(pth)

    roles_lookup, entries_lookup = _collect_roles_and_entries(raw)
    norm_weights, active_raw, _excluded, filter_warnings, weight_drift = filter_and_renormalize_weights(
        raw_weights,
        min_weight=1e-9,
        paths_lookup=paths_lookup,
        roles_lookup=roles_lookup,
        entries_lookup=entries_lookup,
        emit_warnings=emit_warnings,
    )

    member_records: List[Dict[str, Any]] = []
    route_paths: Dict[str, str] = {}
    for name, weight in norm_weights.items():
        abs_ckpt, path_z = resolve_checkpoint_path(
            name,
            paths_lookup,
            payoff_dir=bp.parent,
            repo_root=repo_root,
        )
        ckpt_meta = inspect_checkpoint_cpu(abs_ckpt, fallback_name=name, path_strategy_z=path_z)
        prior_entry = existing_members_by_name.get(name)
        if prior_entry is not None and prior_entry.get("sha256"):
            expected_sha = str(prior_entry["sha256"]).strip().lower()
            actual_sha = str(ckpt_meta["sha256"]).strip().lower()
            if expected_sha and actual_sha != expected_sha:
                raise ValueError(
                    f"SHA-256 mismatch for route '{route_name}' member '{name}': "
                    f"bundle recorded {expected_sha[:12]} vs disk {actual_sha[:12]} ({abs_ckpt})"
                )
        portable_path = _format_portable_path(abs_ckpt, repo_root=repo_root)
        route_paths[name] = portable_path
        member_records.append(
            {
                "name": name,
                "weight": weight,
                "weight_pct": round(100.0 * weight, 4),
                "raw_weight": active_raw[name],
                "path": portable_path,
                "abs_path": abs_ckpt.as_posix(),
                **ckpt_meta,
            }
        )

    env_summary, compat_warnings = validate_members_compatibility(
        member_records,
        allow_version_mismatch=allow_version_mismatch,
        strict_sim_hash=strict_sim_hash,
        payoff_env=None,
        emit_warnings=emit_warnings,
    )

    w_arr = np.asarray([m["weight"] for m in member_records], dtype=np.float64)
    eff_support = float(1.0 / np.sum(np.square(w_arr)))
    weights_sum = float(math.fsum(norm_weights.values()))

    route_meta = raw.get("meta") if isinstance(raw.get("meta"), Mapping) else {}
    route_block: Dict[str, Any] = {
        "route_name": route_name,
        "label": route_label,
        "bundle_path": _format_portable_path(bp, repo_root=repo_root),
        "bundle_abs_path": bp.as_posix(),
        "bundle_sha256": bundle_sha,
        "bundle_schema": bundle_schema or "unknown",
        "source_weights_key": resolved_wkey,
        "weights_sum": round(weights_sum, WEIGHT_ROUND_DIGITS),
        "weight_drift": float(weight_drift),
        "eff_support": round(eff_support, 6),
        "num_active_members": len(member_records),
        "env": env_summary,
        "weights": dict(norm_weights),
        "paths": dict(route_paths),
        "members": member_records,
        "meta": {
            "view": str(route_meta.get("view") or "deploy_minimax"),
            "source_weights_key": resolved_wkey,
            "sim_physics_version": env_summary["sim_physics_version"],
            "v5_mask_version": env_summary["v5_mask_version"],
            "sim_hash": env_summary["sim_hash"],
            "map_summary_dim": env_summary["map_summary_dim"],
            "paths": dict(route_paths),
            "deploy_minimax": {
                "solver": str((route_meta.get("deploy_minimax") or {}).get("solver") or resolved_wkey),
                "eff_support": round(eff_support, 6),
                "weights": dict(norm_weights),
            },
        },
    }
    return route_block, member_records, list(filter_warnings) + list(compat_warnings)


def verify_router_load_cpu(
    router_path: Union[str, Path],
    *,
    offside_map_slug: str = "offside",
    multimap_slug: str = "battle_park",
) -> Dict[str, Any]:
    """
    Instantiate `btdb_live.v5_adapter.V5LiveAgent` on CPU from a `v5_deploy_router_v1` JSON,
    verify RAM deduplication of shared checkpoints, and run a 1-tick synthetic CPU live forward
    pass for EVERY member across BOTH the `offside` route and the `default` (`multimap`) route.
    """
    from btdb_live.config import V5_NUM_TYPES, V5_OBS_DIM, load_specs
    from btdb_live.map_loader import load_map_profile
    from btdb_live.state_tracker import LiveStateTracker
    from btdb_live.v5_adapter import V5LiveAgent
    from btdb_live.vision import DetectedBloon

    rp = Path(router_path).resolve()
    router_data = json.loads(rp.read_text(encoding="utf-8"))
    if str(router_data.get("schema", "")) != ROUTER_SCHEMA:
        raise ValueError(f"Expected {ROUTER_SCHEMA!r}, got {router_data.get('schema')!r}")

    t0 = time.perf_counter()
    specs = load_specs()
    agent = V5LiveAgent(
        router_json=rp,
        map_slug=offside_map_slug,
        device="cpu",
        deterministic=True,
        seed=0,
        specs=specs,
    )
    load_ms = (time.perf_counter() - t0) * 1000.0

    if agent.device.type != "cpu":
        raise RuntimeError(f"Expected CPU device for router verification, got {agent.device}")
    if not agent.is_router:
        raise AssertionError("V5LiveAgent failed to activate map-aware router mode")

    expected_unique_paths = {
        Path(m["abs_path"]).resolve()
        for r_key in ("offside", "default")
        for m in router_data["routes"][r_key]["members"]
    }
    if agent.num_unique_loaded_models != len(expected_unique_paths):
        raise AssertionError(
            f"Shared checkpoint deduplication mismatch: loaded {agent.num_unique_loaded_models} unique models "
            f"vs {len(expected_unique_paths)} unique checkpoint paths"
        )

    routes_report: Dict[str, Any] = {}
    total_verified = 0
    for route_key, test_slug, expected_label in (
        ("offside", offside_map_slug, "offside"),
        ("default", multimap_slug, "multimap"),
    ):
        agent.set_map(test_slug)
        if agent.active_route != route_key or agent.active_route_label != expected_label:
            raise AssertionError(
                f"Router map '{test_slug}' selected route={agent.active_route!r} "
                f"(label={agent.active_route_label!r}), expected {route_key!r} ({expected_label!r})"
            )

        expected_weights = dict(router_data["routes"][route_key]["weights"])
        loaded_names = list(agent.member_names)
        if set(loaded_names) != set(expected_weights.keys()):
            raise AssertionError(
                f"Route '{route_key}' loaded members {loaded_names} != expected {sorted(expected_weights.keys())}"
            )
        w_sum = float(np.sum(agent.member_weights))
        if abs(w_sum - 1.0) >= WEIGHT_DRIFT_TOL:
            raise AssertionError(f"Route '{route_key}' weight sum={w_sum} drifted >= {WEIGHT_DRIFT_TOL}")
        for m_idx, mem in enumerate(agent.members):
            diff = abs(float(agent.member_weights[m_idx]) - float(expected_weights[mem.name]))
            if diff >= WEIGHT_DRIFT_TOL:
                raise AssertionError(
                    f"Route '{route_key}' weight mismatch for '{mem.name}': "
                    f"V5LiveAgent={agent.member_weights[m_idx]} vs router={expected_weights[mem.name]}"
                )

        mprof = load_map_profile(test_slug, legacy_offside=False)
        per_member: Dict[str, Any] = {}
        for idx, mem in enumerate(agent.members):
            non_cpu = [p.device.type for p in mem.model.parameters() if p.device.type != "cpu"]
            if non_cpu:
                raise RuntimeError(f"Route '{route_key}' member '{mem.name}' has non-CPU params: {set(non_cpu)}")

            tracker = LiveStateTracker(specs, practice_mode=False, old_school=False, map_profile=mprof)
            tracker.round_num = 6
            tracker.pregame_remaining_s = 0.0
            tracker.time_s = 45.0
            tracker.round_start_time_s = 40.0
            tracker.cash = 1400.0
            tracker.eco = 350.0
            tracker.lives_p0 = 150
            tracker.lives_p1 = 150

            agent.active_idx = idx
            agent.hx = mem.model.init_hidden(1, device=agent.device, dtype=torch.float32)
            agent.hc = mem.model.init_critic_hidden(1, device=agent.device, dtype=torch.float32)
            agent.wait_ticks_rem = 0
            agent.reserved_intent = None

            synth_bloons = [DetectedBloon(200.0, 200.0, 0.25, 4, 2, 3.0, 2700.0)]
            t_step0 = time.perf_counter()
            decoded, obs_np, tmask = agent.step_live(
                tracker,
                self_ai_bloons=synth_bloons,
                map_profile=mprof,
                respect_wait_cadence=False,
                deterministic=True,
            )
            step_ms = (time.perf_counter() - t_step0) * 1000.0

            if obs_np.shape != (V5_OBS_DIM,) or not bool(np.all(np.isfinite(obs_np))):
                raise AssertionError(f"Route '{route_key}' member '{mem.name}' invalid obs shape={obs_np.shape}")
            if not (0 <= decoded.act_type < V5_NUM_TYPES) or not bool(tmask[decoded.act_type]):
                raise AssertionError(
                    f"Route '{route_key}' member '{mem.name}' illegal action {decoded.act_name} ({decoded.act_type})"
                )
            if not (math.isfinite(decoded.value_est) and 0.0 <= decoded.value_est <= 1.0):
                raise AssertionError(f"Route '{route_key}' member '{mem.name}' invalid value_est={decoded.value_est}")
            if agent.hx is None or not bool(torch.all(torch.isfinite(agent.hx))):
                raise AssertionError(f"Route '{route_key}' member '{mem.name}' non-finite GRU hidden state")

            per_member[mem.name] = {
                "ok": True,
                "obs_dim": int(mem.obs_dim),
                "map_summary_dim": int(mem.map_summary_dim),
                "has_ep_locked_feature": bool(mem.has_ep_locked_feature),
                "act_type": int(decoded.act_type),
                "act_name": str(decoded.act_name),
                "action_short": decoded.format_short(),
                "value_est": round(float(decoded.value_est), 6),
                "hx_norm": round(float(agent.hx.norm().item()), 6),
                "latency_ms": round(float(step_ms), 2),
            }
            total_verified += 1

        routes_report[route_key] = {
            "route_label": expected_label,
            "map_slug": agent.map_slug,
            "num_members_verified": len(per_member),
            "all_members_passed": all(v["ok"] for v in per_member.values()),
            "members": per_member,
        }

    return {
        "verified_load_cpu": True,
        "device": "cpu",
        "load_ms": round(float(load_ms), 2),
        "unique_loaded_models": int(agent.num_unique_loaded_models),
        "num_members_verified": int(total_verified),
        "all_routes_passed": all(r["all_members_passed"] for r in routes_report.values()),
        "all_members_passed": all(r["all_members_passed"] for r in routes_report.values()),
        "routes": routes_report,
    }


def export_deploy_router(
    offside_bundle_path: Union[str, Path],
    multimap_bundle_path: Union[str, Path],
    out_path: Union[str, Path],
    *,
    verify_load_cpu: bool = False,
    offside_map_slug: str = "offside",
    multimap_verify_slug: str = "battle_park",
    allow_version_mismatch: bool = False,
    strict_sim_hash: bool = False,
    repo_root: Path = REPO_ROOT,
    emit_warnings: bool = True,
) -> Dict[str, Any]:
    """
    Combine an Offside deploy bundle and a 65-map multi-map deploy bundle into a verified,
    self-contained `v5_deploy_router_v1` JSON directly consumable by `btdb_live`.
    """
    off_route, off_members, off_warns = _load_and_validate_route_bundle(
        offside_bundle_path,
        route_name="offside",
        route_label="offside",
        allow_version_mismatch=allow_version_mismatch,
        strict_sim_hash=strict_sim_hash,
        repo_root=repo_root,
        emit_warnings=emit_warnings,
    )
    mm_route, mm_members, mm_warns = _load_and_validate_route_bundle(
        multimap_bundle_path,
        route_name="default",
        route_label="multimap",
        allow_version_mismatch=allow_version_mismatch,
        strict_sim_hash=strict_sim_hash,
        repo_root=repo_root,
        emit_warnings=emit_warnings,
    )

    # Validate cross-route SIM_PHYSICS_VERSION / V5_MASK_VERSION compatibility
    combined_for_env: List[Dict[str, Any]] = []
    for r_prefix, m_list in (("offside", off_members), ("default", mm_members)):
        for m in m_list:
            tagged = dict(m)
            tagged["name"] = f"{r_prefix}:{m['name']}"
            combined_for_env.append(tagged)

    combined_env, cross_warns = validate_members_compatibility(
        combined_for_env,
        allow_version_mismatch=allow_version_mismatch,
        strict_sim_hash=strict_sim_hash,
        payoff_env=None,
        emit_warnings=emit_warnings,
    )

    # Deduplicate warning messages while preserving order
    all_warnings: List[str] = []
    for w in off_warns + mm_warns + cross_warns:
        if w not in all_warnings:
            all_warnings.append(w)

    unique_ckpt_paths = {m["abs_path"] for m in off_members + mm_members}
    router: Dict[str, Any] = {
        "schema": ROUTER_SCHEMA,
        "created_utc": _utc_now(),
        "routing_policy": {
            "exact_map_routes": ["offside"],
            "fallback_route": "default",
            "default_route_alias": "multimap",
        },
        "source_bundles": {
            "offside": {
                "path": off_route["bundle_path"],
                "abs_path": off_route["bundle_abs_path"],
                "sha256": off_route["bundle_sha256"],
                "schema": off_route["bundle_schema"],
            },
            "default": {
                "path": mm_route["bundle_path"],
                "abs_path": mm_route["bundle_abs_path"],
                "sha256": mm_route["bundle_sha256"],
                "schema": mm_route["bundle_schema"],
            },
        },
        "env": combined_env,
        "routes": {
            "offside": off_route,
            "default": mm_route,
        },
        "dedup_checkpoint_count": len(unique_ckpt_paths),
        "total_route_member_slots": len(off_members) + len(mm_members),
        "warnings": all_warnings,
        "verification": {"verified_load_cpu": False},
    }

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_name(out_p.name + ".tmp")

    try:
        tmp_p.write_text(json.dumps(router, indent=2) + "\n", encoding="utf-8")
        if verify_load_cpu:
            verif = verify_router_load_cpu(
                tmp_p,
                offside_map_slug=offside_map_slug,
                multimap_slug=multimap_verify_slug,
            )
            router["verification"] = verif
            tmp_p.write_text(json.dumps(router, indent=2) + "\n", encoding="utf-8")
        os.replace(str(tmp_p), str(out_p))
    except Exception:
        if tmp_p.exists():
            try:
                tmp_p.unlink()
            except OSError:
                pass
        raise

    return router


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=(
            "Export a solved payoff JSON (deploy_minimax / QRE / Nash), a single checkpoint "
            "(--single-ckpt), or a map-aware live deployment router (--export-router) into a "
            "verified, self-contained JSON consumable by btdb_live and eval_r14_multimap_suite."
        )
    )
    ap.add_argument("--payoff-json", type=str, default="", help="Input payoff JSON path")
    ap.add_argument(
        "--single-ckpt",
        type=str,
        default="",
        help="Export a verified 1-member v5_deploy_bundle_v1 directly from a single .pt checkpoint",
    )
    ap.add_argument(
        "--member-name",
        type=str,
        default="",
        help="Optional explicit member name for --single-ckpt mode (default: checkpoint stem/tag)",
    )
    ap.add_argument(
        "--export-router",
        action="store_true",
        help="Export a v5_deploy_router_v1 JSON combining --offside-bundle and --multimap-bundle",
    )
    ap.add_argument(
        "--offside-bundle",
        type=str,
        default="",
        help="Input Offside deploy_bundle.json path (required with --export-router)",
    )
    ap.add_argument(
        "--multimap-bundle",
        type=str,
        default="",
        help="Input 65-map multi-map deploy_bundle.json path (required with --export-router)",
    )
    ap.add_argument(
        "--multimap-verify-slug",
        type=str,
        default="battle_park",
        help="Non-Offside map slug used to verify the default/multimap route with --verify-load-cpu (default: battle_park)",
    )
    ap.add_argument("--out", required=True, type=str, help="Output deploy_bundle.json or deploy_router.json path")
    ap.add_argument(
        "--min-weight",
        type=float,
        default=1e-4,
        help="Minimum active mixture weight to include (default: 1e-4)",
    )
    ap.add_argument(
        "--weights-key",
        type=str,
        default="auto",
        help="Mixture key to extract: auto | deploy_minimax | nash_weights | qre_weights | dotted.path (default: auto)",
    )
    ap.add_argument(
        "--ckpt-dir",
        type=str,
        default="",
        help="Optional directory to search for member .pt checkpoints if not resolved from payoff JSON",
    )
    ap.add_argument(
        "--scorecard-json",
        type=str,
        default="",
        help="Optional evaluation scorecard JSON to attach provenance/summary from",
    )
    ap.add_argument(
        "--verify-load-cpu",
        action="store_true",
        help="Instantiate btdb_live V5LiveAgent on CPU and run a 1-tick synthetic forward pass for every member",
    )
    ap.add_argument(
        "--map-slug",
        type=str,
        default="offside",
        help="Map slug for --verify-load-cpu synthetic live tick (default: offside)",
    )
    ap.add_argument(
        "--allow-version-mismatch",
        action="store_true",
        help="Warn instead of failing if SIM_PHYSICS_VERSION or V5_MASK_VERSION differs across members",
    )
    ap.add_argument(
        "--strict-sim-hash",
        action="store_true",
        help="Fail if sim_hash differs across members or vs payoff JSON env.sim_hash",
    )
    ap.add_argument("--quiet", action="store_true", help="Suppress summary printout")
    args = ap.parse_args(argv)

    modes_selected = sum(bool(x) for x in (args.payoff_json, args.single_ckpt, args.export_router))
    if modes_selected != 1:
        ap.error("Specify exactly one mode: --payoff-json <path>, --single-ckpt <ckpt.pt>, or --export-router.")
    if args.export_router and (not args.offside_bundle or not args.multimap_bundle):
        ap.error("--export-router requires both --offside-bundle <off.json> and --multimap-bundle <mm.json>.")
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    # Enforce CPU-only execution in CLI mode
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    args = parse_args(argv)

    if args.export_router:
        router = export_deploy_router(
            offside_bundle_path=args.offside_bundle,
            multimap_bundle_path=args.multimap_bundle,
            out_path=args.out,
            verify_load_cpu=bool(args.verify_load_cpu),
            offside_map_slug=args.map_slug,
            multimap_verify_slug=args.multimap_verify_slug,
            allow_version_mismatch=bool(args.allow_version_mismatch),
            strict_sim_hash=bool(args.strict_sim_hash),
            emit_warnings=False,
        )
        for w_msg in router.get("warnings") or []:
            print(f"[WARN] {w_msg}", file=sys.stderr, flush=True)
        if not args.quiet:
            print(
                f"[export_deploy_bundle] Wrote {args.out} | schema={router['schema']} | "
                f"dedup_ckpts={router['dedup_checkpoint_count']}/{router['total_route_member_slots']}"
            )
            for r_key in ("offside", "default"):
                r = router["routes"][r_key]
                print(
                    f"  route={r_key} ({r['label']}): active={r['num_active_members']} | "
                    f"eff_support={r['eff_support']:.4f} | sum={r['weights_sum']:.9f} "
                    f"(drift={r['weight_drift']:.2e}) | src={r['bundle_path']}"
                )
                for m in r["members"]:
                    print(
                        f"    - {m['name']}: weight={m['weight']:.6f} ({m['weight_pct']:.2f}%) | "
                        f"obs_dim={m['obs_dim']} map_summary_dim={m['map_summary_dim']} "
                        f"sha256={m['sha256'][:12]} | path={m['path']}"
                    )
            ver = router.get("verification") or {}
            if ver.get("verified_load_cpu"):
                print(
                    f"  [CPU VERIFY PASS] router | unique_models={ver['unique_loaded_models']} | "
                    f"members={ver['num_members_verified']} | load={ver['load_ms']:.1f}ms"
                )
                for r_key, rv in (ver.get("routes") or {}).items():
                    print(f"    route={r_key} ({rv['route_label']}) map={rv['map_slug']}:")
                    for m_name, mv in (rv.get("members") or {}).items():
                        print(
                            f"      * {m_name}: act={mv['action_short']} V={mv['value_est']:.4f} "
                            f"|hx|={mv['hx_norm']:.3f} ({mv['latency_ms']:.1f}ms)"
                        )
        return 0

    if args.single_ckpt:
        bundle = export_single_ckpt_bundle(
            ckpt_path=args.single_ckpt,
            out_path=args.out,
            member_name=(args.member_name or None),
            scorecard_json=(args.scorecard_json or None),
            verify_load_cpu=bool(args.verify_load_cpu),
            map_slug=args.map_slug,
            allow_version_mismatch=bool(args.allow_version_mismatch),
            strict_sim_hash=bool(args.strict_sim_hash),
            emit_warnings=False,
        )
    else:
        bundle = export_deploy_bundle(
            payoff_json=args.payoff_json,
            out_path=args.out,
            min_weight=args.min_weight,
            weights_key=args.weights_key,
            ckpt_dir=(args.ckpt_dir or None),
            scorecard_json=(args.scorecard_json or None),
            verify_load_cpu=bool(args.verify_load_cpu),
            map_slug=args.map_slug,
            allow_version_mismatch=bool(args.allow_version_mismatch),
            strict_sim_hash=bool(args.strict_sim_hash),
            emit_warnings=False,
        )
    for w_msg in bundle.get("warnings") or []:
        print(f"[WARN] {w_msg}", file=sys.stderr, flush=True)
    if not args.quiet:
        env = bundle["env"]
        print(
            f"[export_deploy_bundle] Wrote {args.out} | schema={bundle['schema']} | "
            f"key={bundle['source_weights_key']} | active={bundle['num_active_members']} | "
            f"eff_support={bundle['eff_support']:.4f} | sum={bundle['weights_sum']:.9f} "
            f"(drift={bundle['weight_drift']:.2e})"
        )
        print(
            f"  env: SIM_PHYSICS_VERSION={env['sim_physics_version']} | "
            f"V5_MASK_VERSION={env['v5_mask_version']} | "
            f"uniform_sim_hash={env['uniform_sim_hash']} | "
            f"cand_map_summary_dim={env['cand_map_summary_dim']}"
        )
        for m in bundle["members"]:
            print(
                f"  - {m['name']}: weight={m['weight']:.6f} ({m['weight_pct']:.2f}%) | "
                f"obs_dim={m['obs_dim']} z_dim={m['z_dim']} upd={m['update']} tag={m['tag']} | "
                f"sha256={m['sha256'][:12]} | path={m['path']}"
            )
        ver = bundle.get("verification") or {}
        if ver.get("verified_load_cpu"):
            print(
                f"  [CPU VERIFY PASS] map={ver['map_slug']} | "
                f"members={ver['num_members_verified']} | load={ver['load_ms']:.1f}ms"
            )
            for m_name, mv in (ver.get("members") or {}).items():
                print(
                    f"    * {m_name}: act={mv['action_short']} V={mv['value_est']:.4f} "
                    f"|hx|={mv['hx_norm']:.3f} ({mv['latency_ms']:.1f}ms)"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
