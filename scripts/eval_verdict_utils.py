"""
Shared Evaluation Verdict & Matched Tail-Drift Utilities (`scripts/eval_verdict_utils.py`).

Structurally resolves External Council Audit Defects #1 and #2:
  - Defect #1 (Verdict Ignores Known Pool Attackers):
      `evaluate_single_policy_verdict(...)` and `evaluate_portfolio_verdict(...)` ALWAYS compute:
        * `known_pool_max_wr`: worst attacker WR across ALL known pool opponents against the
          exact exported policy or portfolio mixture;
        * `fresh_exploit_max_wr`: worst fresh multi-seed best-iterate exploiter WR across K seeds;
        * `effective_worst_attacker_wr = max(known_pool_max_wr, fresh_exploit_max_wr)`;
        * Full multi-seed best-iterate summary (mean, max, min, per-seed best iterate).
      A verdict NEVER passes if any known pool attacker exceeds the threshold, even when all
      fresh exploiters pass.
  - Defect #2 (Tail-Drift Apples-to-Oranges: `--tier fast` 900g vs `--tier full` 9,800g):
      `compute_matched_tail_drift(baseline_json, final_json)` strictly aligns `fast` reports
      against `--tier full`'s `pooled_fast_subset` (emitting `matched_tier="fast_subset"`), or
      compares `full` vs `full` (`matched_tier="full"`) / `fast` vs `fast` (`matched_tier="fast"`).
      Raises `ValueError` (when `strict=True`, default) or emits a `UserWarning` + `matched=False`
      (when `strict=False`) if an unmatched `fast` vs legacy `full` comparison is attempted.
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union


DEFAULT_THRESHOLD_PCT: float = 68.0
DEFAULT_THRESHOLD_FRAC: float = 0.68

DEFAULT_DRIFT_METRICS: Tuple[str, ...] = (
    "max_20_plus",
    "early_farm_pct",
    "farm_pct",
    "conv_ratio",
    "upg_farm_p1",
    "mean_first_20_round_r8",
    "peak_30_plus_r18",
    "avg_round",
)


def _scale_for_unit(wr_unit: str) -> float:
    u = str(wr_unit).strip().lower()
    if u in ("pct", "percent", "%"):
        return 100.0
    if u in ("frac", "fraction", "prob", "unit"):
        return 1.0
    raise ValueError(f"Unsupported wr_unit={wr_unit!r}; expected 'pct' or 'frac'.")


def _canonical_unit(wr_unit: str) -> str:
    return "pct" if _scale_for_unit(wr_unit) == 100.0 else "frac"


def _validate_wr(val: float, name: str, wr_unit: str) -> float:
    scale = _scale_for_unit(wr_unit)
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"Non-finite WR for {name!r}: {val!r}")
    eps = 1e-6 * scale
    if f < -eps or f > scale + eps:
        raise ValueError(
            f"WR for {name!r} out of bounds for wr_unit={_canonical_unit(wr_unit)!r}: "
            f"got {f} (expected in [0.0, {scale}])."
        )
    return max(0.0, min(scale, f))


def _resolve_threshold(threshold: Optional[float], wr_unit: str) -> float:
    scale = _scale_for_unit(wr_unit)
    if threshold is None:
        return DEFAULT_THRESHOLD_PCT if scale == 100.0 else DEFAULT_THRESHOLD_FRAC
    return _validate_wr(float(threshold), "threshold", wr_unit)


def attacker_wrs_from_defender_wrs(
    defender_wrs: Mapping[str, float],
    *,
    wr_unit: str = "pct",
) -> Dict[str, float]:
    """Converts defender WR (`our_wr_vs_opp`) into attacker WR (`scale - our_wr_vs_opp`)."""
    scale = _scale_for_unit(wr_unit)
    out: Dict[str, float] = {}
    for opp, d_wr in defender_wrs.items():
        v = _validate_wr(d_wr, f"defender_wr[{opp}]", wr_unit)
        out[str(opp)] = round(scale - v, 6)
    return out


# =============================================================================
# Defect #1: Multi-Seed Best-Iterate Summary & Known-Pool-Aware Verdicts
# =============================================================================

def summarize_multiseed_exploiters(
    fresh_exploiter_wrs: Union[Mapping[str, Any], Sequence[Mapping[str, Any]]],
    *,
    wr_unit: str = "pct",
) -> Dict[str, Any]:
    """
    Aggregates fresh exploiter evaluations across K independent seeds using per-seed
    BEST-ITERATE attacker WR (never only the final iterate).

    Accepted `fresh_exploiter_wrs` formats:
      1. Mapping `seed_key -> {iterate_label: wr, ...}`
         e.g. `{"s1": {"u250": 54.0, "u500": 62.5, "u750": 58.0}, ...}`
      2. Mapping `seed_key -> [wr_0, wr_1, ...]` (sequence of iterate WRs)
      3. Mapping `seed_key -> float` (single best-iterate WR for that seed)
      4. Sequence of per-seed dicts:
         `[{"seed": "s1", "iterates": {"u250": 54.0, "u500": 62.5}}, ...]`
         (also accepts `"best_wr"` / `"wr"` key if iterates are pre-reduced).
    """
    unit = _canonical_unit(wr_unit)
    per_seed: Dict[str, Dict[str, Any]] = {}

    entries: List[Tuple[str, Any]] = []
    if isinstance(fresh_exploiter_wrs, Mapping):
        for k, v in fresh_exploiter_wrs.items():
            entries.append((str(k), v))
    elif isinstance(fresh_exploiter_wrs, Sequence) and not isinstance(fresh_exploiter_wrs, (str, bytes)):
        for idx, item in enumerate(fresh_exploiter_wrs):
            if not isinstance(item, Mapping):
                raise ValueError(f"Expected mapping in fresh_exploiter_wrs[{idx}], got {type(item).__name__}")
            s_key = str(item.get("seed", item.get("name", f"seed_{idx + 1}")))
            if "iterates" in item:
                entries.append((s_key, item["iterates"]))
            elif "wrs" in item:
                entries.append((s_key, item["wrs"]))
            elif "best_wr" in item:
                entries.append((s_key, item["best_wr"]))
            elif "wr" in item:
                entries.append((s_key, item["wr"]))
            else:
                raise ValueError(f"Seed entry {s_key!r} missing 'iterates'/'wrs'/'best_wr'/'wr' key.")
    else:
        raise ValueError(
            f"Unsupported fresh_exploiter_wrs type: {type(fresh_exploiter_wrs).__name__}"
        )

    for seed_key, raw_val in entries:
        iter_pairs: List[Tuple[str, float]] = []
        if isinstance(raw_val, Mapping):
            for it_lbl, wr in raw_val.items():
                iter_pairs.append((str(it_lbl), _validate_wr(wr, f"{seed_key}:{it_lbl}", unit)))
        elif isinstance(raw_val, Sequence) and not isinstance(raw_val, (str, bytes)):
            for i_idx, wr in enumerate(raw_val):
                iter_pairs.append((f"iter_{i_idx}", _validate_wr(wr, f"{seed_key}[{i_idx}]", unit)))
        elif isinstance(raw_val, (int, float)):
            iter_pairs.append(("best", _validate_wr(raw_val, seed_key, unit)))
        else:
            raise ValueError(f"Unsupported iterate value for seed {seed_key!r}: {type(raw_val).__name__}")

        if not iter_pairs:
            raise ValueError(f"Seed {seed_key!r} has 0 evaluated iterates.")

        best_iter_lbl, best_wr = max(iter_pairs, key=lambda kv: kv[1])
        final_iter_lbl, final_wr = iter_pairs[-1]
        per_seed[seed_key] = {
            "best_wr": round(float(best_wr), 4),
            "best_iterate": best_iter_lbl,
            "final_wr": round(float(final_wr), 4),
            "final_iterate": final_iter_lbl,
            "num_iterates": len(iter_pairs),
            "iterates": {k: round(float(v), 4) for k, v in iter_pairs},
        }

    num_seeds = len(per_seed)
    if num_seeds == 0:
        return {
            "wr_unit": unit,
            "num_seeds": 0,
            "mean_best_iterate_wr": None,
            "max_best_iterate_wr": None,
            "min_best_iterate_wr": None,
            "worst_seed": None,
            "worst_seed_iterate": None,
            "per_seed": {},
        }

    best_vals = [float(v["best_wr"]) for v in per_seed.values()]
    worst_seed = max(per_seed.keys(), key=lambda s: float(per_seed[s]["best_wr"]))
    mean_best = sum(best_vals) / float(num_seeds)
    max_best = float(per_seed[worst_seed]["best_wr"])
    min_best = min(best_vals)

    return {
        "wr_unit": unit,
        "num_seeds": num_seeds,
        "mean_best_iterate_wr": round(mean_best, 4),
        "max_best_iterate_wr": round(max_best, 4),
        "min_best_iterate_wr": round(min_best, 4),
        "worst_seed": worst_seed,
        "worst_seed_iterate": per_seed[worst_seed]["best_iterate"],
        "per_seed": per_seed,
    }


def _build_verdict_dict(
    *,
    verdict_type: str,
    target_name: str,
    known_pool_attacker_wrs: Mapping[str, float],
    fresh_exploiter_wrs: Union[Mapping[str, Any], Sequence[Mapping[str, Any]]],
    threshold: Optional[float],
    wr_unit: str,
    require_known_pool: bool,
    min_fresh_seeds: int,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    unit = _canonical_unit(wr_unit)
    thresh = _resolve_threshold(threshold, unit)

    validated_pool: Dict[str, float] = {}
    for opp, wr in known_pool_attacker_wrs.items():
        validated_pool[str(opp)] = round(_validate_wr(wr, f"known_pool[{opp}]", unit), 4)

    if require_known_pool and not validated_pool:
        raise ValueError(
            "known_pool_attacker_wrs cannot be empty (Audit Defect #1: verdicts MUST evaluate "
            "all known pool attackers against the exact exported model/portfolio)."
        )

    ms = summarize_multiseed_exploiters(fresh_exploiter_wrs, wr_unit=unit)
    if int(min_fresh_seeds) > 0 and ms["num_seeds"] == 0:
        raise ValueError(
            f"fresh_exploiter_wrs cannot be empty when min_fresh_seeds={min_fresh_seeds}."
        )

    if validated_pool:
        known_worst_name = max(validated_pool.keys(), key=lambda k: validated_pool[k])
        known_max_wr: float = float(validated_pool[known_worst_name])
    else:
        known_worst_name = ""
        known_max_wr = 0.0

    fresh_max_wr: float = float(ms["max_best_iterate_wr"]) if ms["max_best_iterate_wr"] is not None else 0.0
    fresh_worst_seed: Optional[str] = ms["worst_seed"]

    eff_worst_wr = max(known_max_wr, fresh_max_wr)
    if abs(known_max_wr - fresh_max_wr) <= 1e-9:
        eff_source = "tie"
        eff_name = f"{known_worst_name} & {fresh_worst_seed}" if fresh_worst_seed else known_worst_name
    elif known_max_wr > fresh_max_wr:
        eff_source = "known_pool"
        eff_name = known_worst_name
    else:
        eff_source = "fresh_exploiter"
        it_lbl = ms["worst_seed_iterate"]
        eff_name = f"{fresh_worst_seed}:{it_lbl}" if it_lbl else str(fresh_worst_seed)

    tol = 1e-9
    known_passed = bool(known_max_wr <= thresh + tol)
    fresh_passed = bool(fresh_max_wr <= thresh + tol) and (ms["num_seeds"] >= int(min_fresh_seeds))
    passed = bool((eff_worst_wr <= thresh + tol) and known_passed and fresh_passed)

    exceeding_pool = [
        {"attacker": k, "wr": v}
        for k, v in sorted(validated_pool.items(), key=lambda kv: -kv[1])
        if v > thresh + tol
    ]

    failure_reasons: List[str] = []
    if not known_passed:
        failure_reasons.append(
            f"Known pool attacker '{known_worst_name}' achieved {known_max_wr:.2f} > threshold {thresh:.2f} ({unit})."
        )
    if fresh_max_wr > thresh + tol:
        failure_reasons.append(
            f"Fresh exploiter '{fresh_worst_seed}' (best iterate={ms['worst_seed_iterate']}) "
            f"achieved {fresh_max_wr:.2f} > threshold {thresh:.2f} ({unit})."
        )
    if ms["num_seeds"] < int(min_fresh_seeds):
        failure_reasons.append(
            f"Insufficient fresh exploiter seeds: got {ms['num_seeds']} < min_fresh_seeds={min_fresh_seeds}."
        )

    out: Dict[str, Any] = {
        "verdict_type": verdict_type,
        "policy_name": target_name,
        "wr_unit": unit,
        "threshold": round(float(thresh), 4),
        "passed": passed,
        "status": "PASS" if passed else "FAIL",
        "known_pool_count": len(validated_pool),
        "known_pool_max_wr": round(known_max_wr, 4),
        "known_pool_worst_attacker": known_worst_name,
        "known_pool_passed": known_passed,
        "known_pool_exceeding_threshold": exceeding_pool,
        "fresh_exploit_max_wr": round(fresh_max_wr, 4),
        "fresh_exploit_mean_best_iterate_wr": ms["mean_best_iterate_wr"],
        "fresh_exploit_worst_seed": fresh_worst_seed,
        "fresh_exploit_passed": fresh_passed,
        "effective_worst_attacker_wr": round(eff_worst_wr, 4),
        "effective_worst_attacker_source": eff_source,
        "effective_worst_attacker_name": eff_name,
        "multiseed_summary": ms,
        "failure_reasons": failure_reasons,
    }
    if extra:
        out.update(extra)
    return out


def evaluate_single_policy_verdict(
    *,
    known_pool_attacker_wrs: Mapping[str, float],
    fresh_exploiter_wrs: Union[Mapping[str, Any], Sequence[Mapping[str, Any]]],
    threshold: Optional[float] = None,
    policy_name: str = "",
    wr_unit: str = "pct",
    require_known_pool: bool = True,
    min_fresh_seeds: int = 1,
) -> Dict[str, Any]:
    """
    Evaluates a single exported policy against BOTH all known pool opponents AND multi-seed
    fresh exploiters. Computes `effective_worst_attacker_wr = max(known_pool_max_wr, fresh_exploit_max_wr)`.
    """
    return _build_verdict_dict(
        verdict_type="single_policy",
        target_name=policy_name,
        known_pool_attacker_wrs=known_pool_attacker_wrs,
        fresh_exploiter_wrs=fresh_exploiter_wrs,
        threshold=threshold,
        wr_unit=wr_unit,
        require_known_pool=require_known_pool,
        min_fresh_seeds=min_fresh_seeds,
    )


def evaluate_portfolio_verdict(
    *,
    portfolio_weights: Mapping[str, float],
    known_pool_attacker_wrs: Mapping[str, Union[float, Mapping[str, float]]],
    fresh_exploiter_wrs: Union[Mapping[str, Any], Sequence[Mapping[str, Any]]],
    threshold: Optional[float] = None,
    portfolio_name: str = "",
    wr_unit: str = "pct",
    require_known_pool: bool = True,
    min_fresh_seeds: int = 1,
) -> Dict[str, Any]:
    """
    Evaluates an exported defender portfolio mixture against BOTH all known pool opponents
    AND multi-seed fresh exploiters trained against the mixture.

    `known_pool_attacker_wrs` accepts either:
      - Payoff matrix rows `{attacker: {defender: attacker_wr_vs_defender}}`, in which case
        the exact mixture attacker WR `sum_d w[d] * WR(attacker vs d)` is computed for EVERY
        attacker across all active defenders (`w[d] > 0`); OR
      - Pre-evaluated mixture WRs `{attacker: attacker_wr_vs_portfolio}` directly.
    """
    unit = _canonical_unit(wr_unit)
    if not portfolio_weights:
        raise ValueError("portfolio_weights cannot be empty.")

    cleaned_weights: Dict[str, float] = {}
    w_sum = 0.0
    for d_name, w in portfolio_weights.items():
        wf = float(w)
        if not math.isfinite(wf) or wf < -1e-9:
            raise ValueError(f"Invalid portfolio weight for {d_name!r}: {w!r}")
        wf = max(0.0, wf)
        cleaned_weights[str(d_name)] = wf
        w_sum += wf
    if abs(w_sum - 1.0) > 1e-4:
        raise ValueError(f"portfolio_weights must sum to 1.0 (got {w_sum:.6f}).")
    norm_weights = {d: wf / w_sum for d, wf in cleaned_weights.items()}
    active_defenders = {d: wf for d, wf in norm_weights.items() if wf > 1e-9}

    agg_known_pool: Dict[str, float] = {}
    for attacker, raw in known_pool_attacker_wrs.items():
        a_name = str(attacker)
        if isinstance(raw, Mapping):
            mix_wr = 0.0
            for d_name, wf in active_defenders.items():
                if d_name not in raw:
                    raise ValueError(
                        f"Missing payoff entry for known pool attacker {a_name!r} vs active "
                        f"portfolio defender {d_name!r} (weight={wf:.4f})."
                    )
                cell = _validate_wr(raw[d_name], f"matrix[{a_name}][{d_name}]", unit)
                mix_wr += wf * cell
            agg_known_pool[a_name] = round(mix_wr, 4)
        else:
            agg_known_pool[a_name] = round(_validate_wr(raw, f"known_pool[{a_name}]", unit), 4)

    return _build_verdict_dict(
        verdict_type="portfolio",
        target_name=portfolio_name,
        known_pool_attacker_wrs=agg_known_pool,
        fresh_exploiter_wrs=fresh_exploiter_wrs,
        threshold=threshold,
        wr_unit=unit,
        require_known_pool=require_known_pool,
        min_fresh_seeds=min_fresh_seeds,
        extra={
            "portfolio_weights": {d: round(w, 6) for d, w in norm_weights.items()},
            "support_size": len(active_defenders),
            "per_attacker_known_pool_wrs": agg_known_pool,
        },
    )


# =============================================================================
# Defect #2: Matched Tail-Drift Comparison (`fast` vs `pooled_fast_subset` / `full` vs `full`)
# =============================================================================

def _extract_report_tier(report: Mapping[str, Any]) -> str:
    cfg = report.get("config") or {}
    t = str(cfg.get("tier", "")).strip().lower()
    if t not in ("seed", "fast", "full"):
        raise ValueError(f"Eval report missing valid config.tier ('seed'|'fast'|'full'); got {t!r}.")
    return t


def _extract_fast_subset_telemetry(report: Mapping[str, Any]) -> Optional[Mapping[str, Any]]:
    top = report.get("pooled_fast_subset")
    if isinstance(top, Mapping):
        if isinstance(top.get("telemetry"), Mapping):
            return top["telemetry"]
        if "games" in top and "max_20_plus" in top:
            return top
    m1 = (report.get("modules") or {}).get("m1_farming_telemetry") or {}
    sub = m1.get("pooled_fast_subset")
    if isinstance(sub, Mapping):
        if isinstance(sub.get("telemetry"), Mapping):
            return sub["telemetry"]
        return sub
    return None


def _extract_full_games_telemetry(report: Mapping[str, Any]) -> Mapping[str, Any]:
    m1 = (report.get("modules") or {}).get("m1_farming_telemetry") or {}
    p = m1.get("pooled_full_games")
    if not isinstance(p, Mapping):
        raise ValueError("Eval report missing modules.m1_farming_telemetry.pooled_full_games.")
    return p


def _extract_matchup_snapshot(report: Mapping[str, Any], use_fast_subset: bool) -> Dict[str, Optional[float]]:
    if use_fast_subset and isinstance(report.get("pooled_fast_subset"), Mapping):
        pfs = report["pooled_fast_subset"]
        m2 = pfs.get("m2_bot_combat") or {}
        m3 = pfs.get("m3_v4_suite") or {}
        m4 = pfs.get("m4_v5_top4") or {}
        m5 = pfs.get("m5_late_forks") or {}
        return {
            "dfa_ref_wr_pct": m2.get("dfa_ref_wr_pct"),
            "r13_punisher_wr_pct": m2.get("r13_punisher_wr_pct"),
            "m3_v4_macro_v1_wr_pct": m3.get("v4_macro_v1"),
            "m3_c3_t128_fork25_wr_pct": m3.get("c3_t128_fork25"),
            "m4_mean_wr_pct": m4.get("mean_score_pct"),
            "m5_v5_randlock_wr_pct": (m5.get("v5_randlock_anchor") or {}).get("score_pct"),
        }
    mods = report.get("modules") or {}
    m2 = mods.get("m2_bot_combat") or {}
    m3_matches = (mods.get("m3_v4_suite") or {}).get("matches") or {}
    m4 = mods.get("m4_v5_gauntlet") or {}
    m5_ops = (mods.get("m5_late_forks") or {}).get("opponents") or {}
    return {
        "dfa_ref_wr_pct": (m2.get("dfa_ref") or {}).get("wr_pct"),
        "r13_punisher_wr_pct": (m2.get("r13_punisher") or {}).get("wr_pct"),
        "m3_v4_macro_v1_wr_pct": (m3_matches.get("v4_macro_v1") or {}).get("score_pct"),
        "m3_c3_t128_fork25_wr_pct": (m3_matches.get("c3_t128_fork25") or {}).get("score_pct"),
        "m4_mean_wr_pct": m4.get("mean_score_pct"),
        "m5_v5_randlock_wr_pct": (m5_ops.get("v5_randlock_anchor") or {}).get("score_pct"),
    }


def _compute_scalar_delta(
    base_val: Optional[float],
    final_val: Optional[float],
) -> Dict[str, Optional[float]]:
    if base_val is None or final_val is None:
        return {
            "baseline": base_val,
            "final": final_val,
            "delta": None,
            "rel_drift_pct": None,
        }
    b = float(base_val)
    f = float(final_val)
    d = f - b
    rel = (100.0 * d / b) if abs(b) > 1e-12 else None
    return {
        "baseline": round(b, 4),
        "final": round(f, 4),
        "delta": round(d, 4),
        "rel_drift_pct": round(rel, 2) if rel is not None else None,
    }


def compute_matched_tail_drift(
    baseline_json: Mapping[str, Any],
    final_json: Mapping[str, Any],
    *,
    strict: bool = True,
    metrics: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    Computes apples-to-apples tail drift between a baseline and final `eval_offside_farm_suite.py`
    JSON report:
      - `full` vs `full` -> compares `pooled_full_games` vs `pooled_full_games` (`matched_tier="full"`).
      - `fast` vs `fast` -> compares `pooled_full_games` vs `pooled_full_games` (`matched_tier="fast"`).
      - `fast` vs `full` (or `full` vs `fast`) -> compares the `fast` report's `pooled_full_games`
        strictly against the `full` report's `pooled_fast_subset` (`matched_tier="fast_subset"`).
      - Unmatched comparisons (e.g. `fast` vs legacy `full` without `pooled_fast_subset`, or
        `seed` vs `fast`/`full`) raise `ValueError` when `strict=True` (default), or emit a
        `UserWarning` and return `matched=False` when `strict=False`.
    """
    base_tier = _extract_report_tier(baseline_json)
    final_tier = _extract_report_tier(final_json)

    matched = True
    warning_msg: Optional[str] = None
    base_use_fast_sub = False
    final_use_fast_sub = False

    if base_tier == final_tier:
        matched_tier = base_tier
        base_telem = _extract_full_games_telemetry(baseline_json)
        final_telem = _extract_full_games_telemetry(final_json)
    elif {base_tier, final_tier} == {"fast", "full"}:
        if base_tier == "fast":
            base_telem = _extract_full_games_telemetry(baseline_json)
            sub_final = _extract_fast_subset_telemetry(final_json)
            if sub_final is not None:
                final_telem = sub_final
                final_use_fast_sub = True
                matched_tier = "fast_subset"
            else:
                matched = False
                matched_tier = "unmatched_fast_vs_full"
                warning_msg = (
                    "Unmatched tail-drift comparison: baseline is tier='fast' while final is tier='full' "
                    "without 'pooled_fast_subset' (apples-to-oranges 900g vs 9,800g mismatch). "
                    "Re-run final eval with pooled_fast_subset enabled or compare full vs full."
                )
                if strict:
                    raise ValueError(warning_msg)
                warnings.warn(warning_msg, UserWarning, stacklevel=2)
                final_telem = _extract_full_games_telemetry(final_json)
        else:
            final_telem = _extract_full_games_telemetry(final_json)
            sub_base = _extract_fast_subset_telemetry(baseline_json)
            if sub_base is not None:
                base_telem = sub_base
                base_use_fast_sub = True
                matched_tier = "fast_subset"
            else:
                matched = False
                matched_tier = "unmatched_full_vs_fast"
                warning_msg = (
                    "Unmatched tail-drift comparison: baseline is tier='full' without 'pooled_fast_subset' "
                    "while final is tier='fast' (apples-to-oranges 9,800g vs 900g mismatch)."
                )
                if strict:
                    raise ValueError(warning_msg)
                warnings.warn(warning_msg, UserWarning, stacklevel=2)
                base_telem = _extract_full_games_telemetry(baseline_json)
    else:
        matched = False
        matched_tier = f"unmatched_{base_tier}_vs_{final_tier}"
        warning_msg = (
            f"Unmatched tail-drift comparison between tier={base_tier!r} and tier={final_tier!r}."
        )
        if strict:
            raise ValueError(warning_msg)
        warnings.warn(warning_msg, UserWarning, stacklevel=2)
        base_telem = _extract_full_games_telemetry(baseline_json)
        final_telem = _extract_full_games_telemetry(final_json)

    metric_names = tuple(metrics) if metrics is not None else DEFAULT_DRIFT_METRICS
    metric_deltas: Dict[str, Dict[str, Optional[float]]] = {
        m: _compute_scalar_delta(base_telem.get(m), final_telem.get(m))
        for m in metric_names
    }

    base_matchups = _extract_matchup_snapshot(baseline_json, use_fast_subset=base_use_fast_sub)
    final_matchups = _extract_matchup_snapshot(final_json, use_fast_subset=final_use_fast_sub)
    matchup_deltas: Dict[str, Dict[str, Optional[float]]] = {
        k: _compute_scalar_delta(base_matchups.get(k), final_matchups.get(k))
        for k in base_matchups
    }

    m20 = metric_deltas.get("max_20_plus") or _compute_scalar_delta(
        base_telem.get("max_20_plus"), final_telem.get("max_20_plus")
    )

    return {
        "matched": matched,
        "matched_tier": matched_tier,
        "baseline_tier": base_tier,
        "final_tier": final_tier,
        "baseline_games": int(base_telem.get("games", 0)),
        "final_games": int(final_telem.get("games", 0)),
        "max_20_plus_baseline": m20["baseline"],
        "max_20_plus_final": m20["final"],
        "max_20_plus_delta": m20["delta"],
        "max_20_plus_rel_drift_pct": m20["rel_drift_pct"],
        "metrics": metric_deltas,
        "matchup_deltas": matchup_deltas,
        "warning": warning_msg,
    }


# =============================================================================
# Council Step-4: Widened Gate 2A / Gate 2B / Gate 4 Dual-Layer Verification
# =============================================================================

GATE2A_KNOWN_REGIMES: Tuple[str, ...] = (
    "known_offside",
    "known_mm24",
    "known_long4_42k",
)
GATE2A_FRESH_REGIMES: Tuple[str, ...] = (
    "fresh_3seed_mm24",
    "fresh_3seed_offside",
)
GATE2A_REQUIRED_REGIMES: Tuple[str, ...] = GATE2A_KNOWN_REGIMES + GATE2A_FRESH_REGIMES

GATE2B_DEFAULT_REQUIRED_ROUTES: Tuple[str, ...] = (
    "off100_s3_rush",
    "off100_s1_main",
    "long4_endurance_42k",
)

GATE4_REQUIRED_CAPABILITY_CHECKS: Tuple[str, ...] = (
    "A_pre20",
    "R7",
    "BRF",
    "GZ",
    "mirror_r35_45",
)
GATE4_ALL_REQUIRED_CHECKS: Tuple[str, ...] = GATE4_REQUIRED_CAPABILITY_CHECKS + ("live_obs_parity",)


def _normalize_portfolio_weights(portfolio_weights: Mapping[str, float]) -> Dict[str, float]:
    if not portfolio_weights:
        raise ValueError("portfolio_weights cannot be empty.")
    cleaned: Dict[str, float] = {}
    w_sum = 0.0
    for d_name, w in portfolio_weights.items():
        wf = float(w)
        if not math.isfinite(wf) or wf < -1e-9:
            raise ValueError(f"Invalid portfolio weight for {d_name!r}: {w!r}")
        wf = max(0.0, wf)
        cleaned[str(d_name)] = wf
        w_sum += wf
    if abs(w_sum - 1.0) > 1e-4:
        raise ValueError(f"portfolio_weights must sum to 1.0 (got {w_sum:.6f}).")
    return {d: wf / w_sum for d, wf in cleaned.items()}


def _resolve_known_regime_wrs(
    regime_name: str,
    raw_map: Mapping[str, Union[float, Mapping[str, float]]],
    *,
    wr_unit: str,
    active_defenders: Optional[Mapping[str, float]] = None,
) -> Dict[str, float]:
    resolved: Dict[str, float] = {}
    for attacker, val in raw_map.items():
        a_name = str(attacker)
        if isinstance(val, Mapping):
            if not active_defenders:
                raise ValueError(
                    f"Gate 2A regime {regime_name!r} attacker {a_name!r} provided a defender payoff dict "
                    "without portfolio_weights."
                )
            mix_wr = 0.0
            for d_name, wf in active_defenders.items():
                if d_name not in val:
                    raise ValueError(
                        f"Missing payoff entry in {regime_name!r} for attacker {a_name!r} "
                        f"vs active portfolio defender {d_name!r} (weight={wf:.4f})."
                    )
                cell = _validate_wr(val[d_name], f"{regime_name}[{a_name}][{d_name}]", wr_unit)
                mix_wr += wf * cell
            resolved[a_name] = round(mix_wr, 4)
        else:
            resolved[a_name] = round(_validate_wr(val, f"{regime_name}[{a_name}]", wr_unit), 4)
    return resolved


def evaluate_gate_2a(
    *,
    known_offside: Optional[Mapping[str, Union[float, Mapping[str, float]]]] = None,
    known_mm24: Optional[Mapping[str, Union[float, Mapping[str, float]]]] = None,
    known_long4_42k: Optional[Mapping[str, Union[float, Mapping[str, float]]]] = None,
    fresh_3seed_mm24: Optional[Union[Mapping[str, Any], Sequence[Mapping[str, Any]]]] = None,
    fresh_3seed_offside: Optional[Union[Mapping[str, Any], Sequence[Mapping[str, Any]]]] = None,
    portfolio_weights: Optional[Mapping[str, float]] = None,
    threshold: Optional[float] = None,
    wr_unit: str = "pct",
    min_fresh_seeds: int = 3,
    extra_known_regimes: Optional[Mapping[str, Mapping[str, Union[float, Mapping[str, float]]]]] = None,
    extra_fresh_regimes: Optional[Mapping[str, Union[Mapping[str, Any], Sequence[Mapping[str, Any]]]]] = None,
) -> Dict[str, Any]:
    """
    Widened Gate 2A evaluator across ALL 5 required regimes:
      - `known_offside`
      - `known_mm24`
      - `known_long4_42k`
      - `fresh_3seed_mm24`
      - `fresh_3seed_offside`
    Reports `effective_worst_attacker_wr`, `worst_attacker_name`, `worst_regime`, and EVERY
    individual attacker strictly exceeding `threshold`.
    """
    unit = _canonical_unit(wr_unit)
    thresh = _resolve_threshold(threshold, unit)
    tol = 1e-9

    active_defenders: Optional[Dict[str, float]] = None
    if portfolio_weights is not None:
        norm_w = _normalize_portfolio_weights(portfolio_weights)
        active_defenders = {d: w for d, w in norm_w.items() if w > 1e-9}

    known_inputs: List[Tuple[str, Optional[Mapping[str, Union[float, Mapping[str, float]]]], bool]] = [
        ("known_offside", known_offside, True),
        ("known_mm24", known_mm24, True),
        ("known_long4_42k", known_long4_42k, True),
    ]
    if extra_known_regimes:
        for rname, rmap in extra_known_regimes.items():
            known_inputs.append((str(rname), rmap, False))

    fresh_inputs: List[Tuple[str, Optional[Union[Mapping[str, Any], Sequence[Mapping[str, Any]]]], bool]] = [
        ("fresh_3seed_mm24", fresh_3seed_mm24, True),
        ("fresh_3seed_offside", fresh_3seed_offside, True),
    ]
    if extra_fresh_regimes:
        for rname, rdata in extra_fresh_regimes.items():
            fresh_inputs.append((str(rname), rdata, False))

    per_regime: Dict[str, Dict[str, Any]] = {}
    attackers_over_threshold: List[Dict[str, Any]] = []
    failure_reasons: List[str] = []

    worst_wr = -1.0
    worst_attacker = ""
    worst_regime = ""
    all_passed = True

    for rname, rmap, is_required in known_inputs:
        if rmap is None or len(rmap) == 0:
            if is_required:
                all_passed = False
                msg = f"Gate 2A missing or empty required known regime {rname!r}."
                failure_reasons.append(msg)
                per_regime[rname] = {
                    "kind": "known",
                    "passed": False,
                    "missing": True,
                    "count": 0,
                    "max_wr": None,
                    "worst_attacker": None,
                    "exceeding_threshold": [],
                }
            continue
        resolved = _resolve_known_regime_wrs(rname, rmap, wr_unit=unit, active_defenders=active_defenders)
        r_worst_name = max(resolved.keys(), key=lambda k: resolved[k])
        r_max_wr = float(resolved[r_worst_name])
        exceeding = [
            {"regime": rname, "attacker": k, "wr": round(v, 4)}
            for k, v in sorted(resolved.items(), key=lambda kv: -kv[1])
            if v > thresh + tol
        ]
        r_passed = (r_max_wr <= thresh + tol)
        if not r_passed:
            all_passed = False
            failure_reasons.append(
                f"Gate 2A [{rname}] attacker '{r_worst_name}' achieved {r_max_wr:.2f} > threshold {thresh:.2f} ({unit})."
            )
        attackers_over_threshold.extend(exceeding)
        if r_max_wr > worst_wr:
            worst_wr = r_max_wr
            worst_attacker = r_worst_name
            worst_regime = rname
        per_regime[rname] = {
            "kind": "known",
            "passed": r_passed,
            "missing": False,
            "count": len(resolved),
            "max_wr": round(r_max_wr, 4),
            "worst_attacker": r_worst_name,
            "per_attacker_wrs": resolved,
            "exceeding_threshold": exceeding,
        }

    for rname, rdata, is_required in fresh_inputs:
        if rdata is None or (isinstance(rdata, (Mapping, Sequence)) and len(rdata) == 0):
            if is_required:
                all_passed = False
                failure_reasons.append(f"Gate 2A missing or empty required fresh regime {rname!r}.")
                per_regime[rname] = {
                    "kind": "fresh",
                    "passed": False,
                    "missing": True,
                    "num_seeds": 0,
                    "max_wr": None,
                    "worst_attacker": None,
                    "exceeding_threshold": [],
                }
            continue
        ms = summarize_multiseed_exploiters(rdata, wr_unit=unit)
        n_seeds = int(ms["num_seeds"])
        r_max_wr = float(ms["max_best_iterate_wr"]) if ms["max_best_iterate_wr"] is not None else 0.0
        w_seed = ms["worst_seed"]
        w_iter = ms["worst_seed_iterate"]
        r_worst_name = f"{w_seed}:{w_iter}" if (w_seed and w_iter) else str(w_seed or "")

        exceeding = []
        for s_key, s_info in sorted(ms["per_seed"].items(), key=lambda kv: -float(kv[1]["best_wr"])):
            bw = float(s_info["best_wr"])
            if bw > thresh + tol:
                lbl = f"{s_key}:{s_info['best_iterate']}"
                exceeding.append({"regime": rname, "attacker": lbl, "wr": round(bw, 4)})
        attackers_over_threshold.extend(exceeding)

        seeds_ok = n_seeds >= int(min_fresh_seeds)
        wr_ok = (n_seeds > 0) and (r_max_wr <= thresh + tol)
        r_passed = bool(seeds_ok and wr_ok)
        if not seeds_ok:
            all_passed = False
            failure_reasons.append(
                f"Gate 2A [{rname}] insufficient fresh seeds: got {n_seeds} < min_fresh_seeds={int(min_fresh_seeds)}."
            )
        if n_seeds > 0 and not wr_ok:
            all_passed = False
            failure_reasons.append(
                f"Gate 2A [{rname}] fresh exploiter '{r_worst_name}' achieved {r_max_wr:.2f} > threshold {thresh:.2f} ({unit})."
            )
        if n_seeds > 0 and r_max_wr > worst_wr:
            worst_wr = r_max_wr
            worst_attacker = r_worst_name
            worst_regime = rname

        per_regime[rname] = {
            "kind": "fresh",
            "passed": r_passed,
            "missing": False,
            "num_seeds": n_seeds,
            "max_wr": round(r_max_wr, 4) if n_seeds > 0 else None,
            "mean_best_iterate_wr": ms["mean_best_iterate_wr"],
            "worst_attacker": r_worst_name if n_seeds > 0 else None,
            "multiseed_summary": ms,
            "exceeding_threshold": exceeding,
        }

    attackers_over_threshold.sort(key=lambda item: (-float(item["wr"]), str(item["regime"]), str(item["attacker"])))
    eff_worst = round(worst_wr, 4) if worst_wr >= 0.0 else 0.0

    return {
        "gate": "gate_2a",
        "wr_unit": unit,
        "threshold": round(float(thresh), 4),
        "passed": bool(all_passed),
        "status": "PASS" if all_passed else "FAIL",
        "effective_worst_attacker_wr": eff_worst,
        "worst_attacker_name": worst_attacker,
        "worst_regime": worst_regime,
        "attackers_over_threshold": attackers_over_threshold,
        "per_regime": per_regime,
        "failure_reasons": failure_reasons,
    }


def evaluate_gate_2b(
    gate2b_routes: Optional[Mapping[str, Any]],
    *,
    threshold: Optional[float] = None,
    wr_unit: str = "pct",
    required_routes: Sequence[str] = GATE2B_DEFAULT_REQUIRED_ROUTES,
) -> Dict[str, Any]:
    """
    Evaluates Gate 2B across ALL `mode=0` specialist red-team routes (e.g.,
    `off100_s3_rush`, `off100_s1_main`, `long4_endurance_42k`).
    Rejects any route reporting `mode != 0` (must be pure neural `mode=0` red-team).
    """
    unit = _canonical_unit(wr_unit)
    thresh = _resolve_threshold(threshold, unit)
    tol = 1e-9

    routes_map: Dict[str, Any] = dict(gate2b_routes) if gate2b_routes is not None else {}
    all_route_names: List[str] = list(dict.fromkeys([str(r) for r in required_routes] + [str(k) for k in routes_map.keys()]))

    per_route: Dict[str, Dict[str, Any]] = {}
    routes_over_threshold: List[Dict[str, Any]] = []
    failure_reasons: List[str] = []
    all_passed = True
    worst_wr = -1.0
    worst_route = ""

    if not all_route_names:
        all_passed = False
        failure_reasons.append("Gate 2B has no evaluated mode=0 specialist red-team routes.")

    for rname in all_route_names:
        is_req = rname in required_routes
        if rname not in routes_map or routes_map[rname] is None:
            if is_req:
                all_passed = False
                failure_reasons.append(f"Gate 2B missing required mode=0 red-team route {rname!r}.")
                per_route[rname] = {"passed": False, "missing": True, "best_wr": None, "mode": None}
            continue

        raw = routes_map[rname]
        mode_val = 0
        best_iter = "best"
        if isinstance(raw, Mapping):
            if "mode" in raw and raw["mode"] is not None:
                mode_val = int(raw["mode"])
            if "iterates" in raw or "wrs" in raw or "best_wr" in raw or "wr" in raw:
                ms = summarize_multiseed_exploiters([{"seed": rname, **raw}], wr_unit=unit)
                best_wr = float(ms["max_best_iterate_wr"])
                best_iter = str(ms["worst_seed_iterate"] or "best")
            elif all(isinstance(v, (int, float)) for v in raw.values()) and len(raw) > 0:
                ms = summarize_multiseed_exploiters({rname: raw}, wr_unit=unit)
                best_wr = float(ms["max_best_iterate_wr"])
                best_iter = str(ms["worst_seed_iterate"] or "best")
            else:
                ms = summarize_multiseed_exploiters(raw, wr_unit=unit)
                if ms["num_seeds"] == 0:
                    all_passed = False
                    failure_reasons.append(f"Gate 2B route {rname!r} has 0 evaluated iterates/seeds.")
                    per_route[rname] = {"passed": False, "missing": True, "best_wr": None, "mode": mode_val}
                    continue
                best_wr = float(ms["max_best_iterate_wr"])
                best_iter = f"{ms['worst_seed']}:{ms['worst_seed_iterate']}"
        elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
            ms = summarize_multiseed_exploiters({rname: raw}, wr_unit=unit)
            best_wr = float(ms["max_best_iterate_wr"])
            best_iter = str(ms["worst_seed_iterate"] or "best")
        else:
            best_wr = _validate_wr(raw, f"gate2b[{rname}]", unit)

        mode_ok = (mode_val == 0)
        wr_ok = (best_wr <= thresh + tol)
        r_passed = bool(mode_ok and wr_ok)
        if not mode_ok:
            all_passed = False
            failure_reasons.append(
                f"Gate 2B route '{rname}' ran with mode={mode_val} (expected mode=0 neural red-team)."
            )
        if not wr_ok:
            all_passed = False
            routes_over_threshold.append(
                {"route": rname, "wr": round(best_wr, 4), "best_iterate": best_iter, "mode": mode_val}
            )
            failure_reasons.append(
                f"Gate 2B route '{rname}' ({best_iter}) achieved {best_wr:.2f} > threshold {thresh:.2f} ({unit})."
            )
        if best_wr > worst_wr:
            worst_wr = best_wr
            worst_route = rname

        per_route[rname] = {
            "passed": r_passed,
            "missing": False,
            "mode": mode_val,
            "best_wr": round(best_wr, 4),
            "best_iterate": best_iter,
        }

    routes_over_threshold.sort(key=lambda item: (-float(item["wr"]), str(item["route"])))
    return {
        "gate": "gate_2b",
        "wr_unit": unit,
        "threshold": round(float(thresh), 4),
        "passed": bool(all_passed),
        "status": "PASS" if all_passed else "FAIL",
        "worst_route": worst_route,
        "worst_route_wr": round(worst_wr, 4) if worst_wr >= 0.0 else 0.0,
        "routes_over_threshold": routes_over_threshold,
        "per_route": per_route,
        "failure_reasons": failure_reasons,
    }


def _eval_gate4_single_check(
    name: str,
    raw: Any,
    thresh_spec: Any = None,
) -> Tuple[bool, Dict[str, Any], Optional[str]]:
    if raw is None:
        return False, {"passed": False, "missing": True}, f"Gate 4 missing required check {name!r}."
    if isinstance(raw, bool):
        passed = bool(raw)
        reason = None if passed else f"Gate 4 check {name!r} failed (passed=False)."
        return passed, {"passed": passed}, reason
    if isinstance(raw, Mapping):
        rec = dict(raw)
        if "passed" in rec:
            passed = bool(rec["passed"])
            reason = None if passed else f"Gate 4 check {name!r} failed ({rec})."
            rec["passed"] = passed
            return passed, rec, reason
        if "value" in rec and ("min" in rec or "max" in rec):
            val = float(rec["value"])
            if not math.isfinite(val):
                raise ValueError(f"Non-finite Gate 4 value for {name!r}: {val!r}")
            ok = True
            if "min" in rec:
                ok = ok and (val >= float(rec["min"]) - 1e-9)
            if "max" in rec:
                ok = ok and (val <= float(rec["max"]) + 1e-9)
            rec["passed"] = bool(ok)
            reason = None if ok else f"Gate 4 check {name!r} value={val} failed bounds ({rec})."
            return bool(ok), rec, reason
        if "actual" in rec and "target" in rec:
            val = float(rec["actual"])
            tgt = float(rec["target"])
            if not (math.isfinite(val) and math.isfinite(tgt)):
                raise ValueError(f"Non-finite Gate 4 actual/target for {name!r}.")
            op = str(rec.get("op", ">=")).strip()
            ok = (val <= tgt + 1e-9) if op in ("<=", "le") else (val >= tgt - 1e-9)
            rec["passed"] = bool(ok)
            reason = None if ok else f"Gate 4 check {name!r} actual={val} failed {op} target={tgt}."
            return bool(ok), rec, reason
        raise ValueError(
            f"Gate 4 check {name!r} mapping must contain 'passed', ('value' & 'min'/'max'), or ('actual' & 'target')."
        )
    if isinstance(raw, (int, float)):
        val = float(raw)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite Gate 4 numeric value for {name!r}: {raw!r}")
        if thresh_spec is None:
            raise ValueError(
                f"Gate 4 numeric check {name!r}={val} requires a threshold in gate4_thresholds or a dict/bool."
            )
        if isinstance(thresh_spec, Mapping):
            op = str(thresh_spec.get("op", ">=")).strip()
            tgt = float(thresh_spec.get("target", thresh_spec.get("min", thresh_spec.get("max"))))
        elif isinstance(thresh_spec, (tuple, list)) and len(thresh_spec) == 2:
            op = str(thresh_spec[0]).strip()
            tgt = float(thresh_spec[1])
        else:
            op = ">="
            tgt = float(thresh_spec)
        ok = (val <= tgt + 1e-9) if op in ("<=", "le") else (val >= tgt - 1e-9)
        reason = None if ok else f"Gate 4 check {name!r} value={val} failed {op} {tgt}."
        return bool(ok), {"passed": bool(ok), "value": val, "op": op, "target": tgt}, reason
    raise ValueError(f"Unsupported Gate 4 check {name!r} type: {type(raw).__name__}")


def evaluate_gate_4(
    gate4: Optional[Mapping[str, Any]],
    *,
    gate4_thresholds: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Evaluates Gate 4 across:
      - `A_pre20`, `R7`, `BRF`, `GZ`, `mirror_r35_45`
      - `live_obs_parity`: strictly requires `max_live_obs_diff == 0.0` AND `mask_mismatches == 0`.
    """
    g4_map: Dict[str, Any] = dict(gate4) if gate4 is not None else {}
    th_map: Dict[str, Any] = dict(gate4_thresholds) if gate4_thresholds is not None else {}

    checks: Dict[str, Dict[str, Any]] = {}
    failed_checks: List[str] = []
    failure_reasons: List[str] = []

    for cname in GATE4_REQUIRED_CAPABILITY_CHECKS:
        ok, rec, reason = _eval_gate4_single_check(cname, g4_map.get(cname), th_map.get(cname))
        checks[cname] = rec
        if not ok:
            failed_checks.append(cname)
            if reason:
                failure_reasons.append(reason)

    # Strict live_obs_parity check (max_live_obs_diff == 0.0 and mask_mismatches == 0)
    lop_raw = g4_map.get("live_obs_parity")
    if not isinstance(lop_raw, Mapping):
        lop_rec: Dict[str, Any] = {
            "passed": False,
            "missing": True,
            "max_live_obs_diff": None,
            "mask_mismatches": None,
        }
        failed_checks.append("live_obs_parity")
        failure_reasons.append("Gate 4 missing required 'live_obs_parity' dict.")
    else:
        has_diff = "max_live_obs_diff" in lop_raw and lop_raw["max_live_obs_diff"] is not None
        has_mm = "mask_mismatches" in lop_raw and lop_raw["mask_mismatches"] is not None
        if not (has_diff and has_mm):
            lop_rec = {
                **dict(lop_raw),
                "passed": False,
                "max_live_obs_diff": lop_raw.get("max_live_obs_diff"),
                "mask_mismatches": lop_raw.get("mask_mismatches"),
            }
            failed_checks.append("live_obs_parity")
            failure_reasons.append(
                "Gate 4 'live_obs_parity' must include both 'max_live_obs_diff' and 'mask_mismatches'."
            )
        else:
            diff_v = float(lop_raw["max_live_obs_diff"])
            mm_raw = lop_raw["mask_mismatches"]
            if isinstance(mm_raw, bool):
                raise ValueError(f"live_obs_parity.mask_mismatches must be int, got bool {mm_raw!r}")
            mm_v = int(mm_raw)
            explicit_ok = bool(lop_raw.get("passed", True))
            diff_ok = math.isfinite(diff_v) and (abs(diff_v) == 0.0)
            mm_ok = (mm_v == 0)
            lop_ok = bool(explicit_ok and diff_ok and mm_ok)
            lop_rec = {
                **dict(lop_raw),
                "passed": lop_ok,
                "max_live_obs_diff": diff_v,
                "mask_mismatches": mm_v,
            }
            if not lop_ok:
                failed_checks.append("live_obs_parity")
                if not diff_ok:
                    failure_reasons.append(
                        f"Gate 4 live_obs_parity failed: max_live_obs_diff={diff_v!r} != 0.0."
                    )
                if not mm_ok:
                    failure_reasons.append(
                        f"Gate 4 live_obs_parity failed: mask_mismatches={mm_v} != 0."
                    )
                if not explicit_ok and diff_ok and mm_ok:
                    failure_reasons.append("Gate 4 live_obs_parity explicitly marked passed=False.")

    checks["live_obs_parity"] = lop_rec
    passed = len(failed_checks) == 0

    return {
        "gate": "gate_4",
        "passed": passed,
        "status": "PASS" if passed else "FAIL",
        "checks": checks,
        "live_obs_parity": lop_rec,
        "failed_checks": failed_checks,
        "failure_reasons": failure_reasons,
    }


def evaluate_dual_layer_verdict(
    *,
    policy_name: str = "",
    known_offside: Optional[Mapping[str, Union[float, Mapping[str, float]]]] = None,
    known_mm24: Optional[Mapping[str, Union[float, Mapping[str, float]]]] = None,
    known_long4_42k: Optional[Mapping[str, Union[float, Mapping[str, float]]]] = None,
    fresh_3seed_mm24: Optional[Union[Mapping[str, Any], Sequence[Mapping[str, Any]]]] = None,
    fresh_3seed_offside: Optional[Union[Mapping[str, Any], Sequence[Mapping[str, Any]]]] = None,
    gate2b_routes: Optional[Mapping[str, Any]] = None,
    gate4: Optional[Mapping[str, Any]] = None,
    portfolio_weights: Optional[Mapping[str, float]] = None,
    threshold_2a: Optional[float] = None,
    threshold_2b: Optional[float] = None,
    threshold: Optional[float] = None,
    wr_unit: str = "pct",
    min_fresh_seeds: int = 3,
    required_gate2b_routes: Sequence[str] = GATE2B_DEFAULT_REQUIRED_ROUTES,
    gate4_thresholds: Optional[Mapping[str, Any]] = None,
    extra_known_regimes: Optional[Mapping[str, Mapping[str, Union[float, Mapping[str, float]]]]] = None,
    extra_fresh_regimes: Optional[Mapping[str, Union[Mapping[str, Any], Sequence[Mapping[str, Any]]]]] = None,
) -> Dict[str, Any]:
    """
    Unified Dual-Layer Promotion Verdict evaluating:
      - Widened **Gate 2A** across ALL 5 regimes (`known_offside`, `known_mm24`, `known_long4_42k`,
        `fresh_3seed_mm24`, `fresh_3seed_offside`), reporting `effective_worst_attacker_wr`,
        `worst_attacker_name`, `worst_regime`, and every individual attacker over threshold;
      - **Gate 2B** across ALL `mode=0` specialist red-team routes (e.g., `off100_s3_rush`,
        `off100_s1_main`, `long4_endurance_42k`);
      - **Gate 4** across `A_pre20`, `R7`, `BRF`, `GZ`, `mirror_r35_45`, and strict
        `live_obs_parity` (`max_live_obs_diff == 0.0`, `mask_mismatches == 0`).

    Passes ONLY when Gate 2A, Gate 2B, AND Gate 4 all pass simultaneously.
    """
    unit = _canonical_unit(wr_unit)
    t_2a = threshold_2a if threshold_2a is not None else threshold
    t_2b = threshold_2b if threshold_2b is not None else t_2a

    g2a = evaluate_gate_2a(
        known_offside=known_offside,
        known_mm24=known_mm24,
        known_long4_42k=known_long4_42k,
        fresh_3seed_mm24=fresh_3seed_mm24,
        fresh_3seed_offside=fresh_3seed_offside,
        portfolio_weights=portfolio_weights,
        threshold=t_2a,
        wr_unit=unit,
        min_fresh_seeds=min_fresh_seeds,
        extra_known_regimes=extra_known_regimes,
        extra_fresh_regimes=extra_fresh_regimes,
    )
    g2b = evaluate_gate_2b(
        gate2b_routes,
        threshold=t_2b,
        wr_unit=unit,
        required_routes=required_gate2b_routes,
    )
    g4 = evaluate_gate_4(
        gate4,
        gate4_thresholds=gate4_thresholds,
    )

    passed = bool(g2a["passed"] and g2b["passed"] and g4["passed"])
    failure_reasons = list(g2a["failure_reasons"]) + list(g2b["failure_reasons"]) + list(g4["failure_reasons"])

    return {
        "verdict_type": "dual_layer",
        "policy_name": str(policy_name),
        "wr_unit": unit,
        "passed": passed,
        "status": "PASS" if passed else "FAIL",
        "gate_2a_passed": bool(g2a["passed"]),
        "gate_2b_passed": bool(g2b["passed"]),
        "gate_4_passed": bool(g4["passed"]),
        "effective_worst_attacker_wr": g2a["effective_worst_attacker_wr"],
        "worst_attacker_name": g2a["worst_attacker_name"],
        "worst_regime": g2a["worst_regime"],
        "attackers_over_threshold": g2a["attackers_over_threshold"],
        "overall_worst_attacker_wr": round(
            max(float(g2a["effective_worst_attacker_wr"]), float(g2b["worst_route_wr"])), 4
        ),
        "gate_2a": g2a,
        "gate_2b": g2b,
        "gate_4": g4,
        "failure_reasons": failure_reasons,
    }
