"""
Phase 0.3 Probe — Close R13 Parity Proof (R1 -> terminal, ZERO state edits).

Evaluates patched `DFAReferenceController` (`scripts/test_dfa_feasibility.py`) against:
  1. Frozen `checkpoints_sanity/exp_vs_dfa_ref/spatial_latest.pt`
  2. Fresh adaptive 650-update exploiter `checkpoints_phase0/exp_vs_patched_dfa_ref/spatial_latest.pt`

Protocol:
  - R1 -> terminal with ZERO state edits (`frame_skip=6`, `max_ticks=20000`, `wait1_only=True`, `sim2real=True`)
  - 200 fresh unused seeds (`98001..98200`) x 2 seats = 400 mirrored games per matchup
  - Native `T=1.0/stoch` (stateless per-env RNG, GRU reset per game)
  - Reports W-D-L, `(W+0.5D)/N` with paired-by-seed bootstrap 95% CI, P0/P1 breakdown,
    terminal round histogram, winning/losing round histograms, and top sends per game/win.

Outputs:
  - logs/phase0_probes/r13_parity_games.jsonl
  - logs/phase0_probes/r13_parity_report.json
  - logs/phase0_probes/r13_parity_report.md
"""

from __future__ import annotations

import argparse
import collections
import datetime as _dt
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("RAYON_NUM_THREADS", str(max(1, (os.cpu_count() or 12) - 1)))

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import btdb_env
from rl.train_spatial import (
    SPATIAL_NUM_TYPES,
    V4_OBS_DIM,
    _make_bit_masks_64,
    build_sim2real_obs_mask,
    load_spatial_model,
)
from rl.train_v5 import V5_ORACLE_K_DEFAULT
from scripts.eval_spatial_scoreboard import SPATIAL_ACTION_NAMES
from scripts.eval_teacher_transfer import EXPECTED_SIM_HASH, git_short_rev, sha256_file
from scripts.test_dfa_feasibility import build_oracle_role_priority
from scripts.train_exploiter_vs_dfa_ref import _eval_seat_batch, paired_seed_score_bootstrap

DATA_DIR = "data"
MAP_PATH = "data/maps/offside.toml"
OUT_DIR = REPO_ROOT / "logs" / "phase0_probes"
FRAME_SKIP = 6
MAX_TICKS = 20000
SEED_BASE = 98001
N_SEEDS = 200  # 98001..98200 x 2 seats = 400 mirrored games
BOOT_RESAMPLES = 5000

SEND_INDICES = [i for i, n in enumerate(SPATIAL_ACTION_NAMES) if n.startswith("Send_")]
IDX_BB = SPATIAL_ACTION_NAMES.index("BloonBoost")
IDX_TB = SPATIAL_ACTION_NAMES.index("TowerBoost")


def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _summarize_matchup(
    label: str,
    ckpt_path: Path,
    recs: List[Dict[str, Any]],
    boot_seed: int,
) -> Dict[str, Any]:
    n = len(recs)
    # recs are from the EXPLOITER's perspective (outcome == "W" means exploiter won, "L" means DFA won)
    exp_w = sum(1 for r in recs if r["outcome"] == "W")
    draws = sum(1 for r in recs if r["outcome"] == "D")
    dfa_w = sum(1 for r in recs if r["outcome"] == "L")

    boot_exp = paired_seed_score_bootstrap(recs, n_resamples=BOOT_RESAMPLES, boot_seed=boot_seed)
    dfa_recs = [{**r, "score": 1.0 - float(r["score"])} for r in recs]
    boot_dfa = paired_seed_score_bootstrap(dfa_recs, n_resamples=BOOT_RESAMPLES, boot_seed=boot_seed + 1)

    def _seat(s_idx: int) -> Dict[str, Any]:
        sub = [r for r in recs if r["seat"] == s_idx]
        sw = sum(1 for r in sub if r["outcome"] == "W")
        sd = sum(1 for r in sub if r["outcome"] == "D")
        sl = sum(1 for r in sub if r["outcome"] == "L")
        return {
            "exp_wdl": f"{sw}-{sd}-{sl}",
            "exp_score_pct": round(100.0 * (sw + 0.5 * sd) / max(len(sub), 1), 2),
            "dfa_score_pct": round(100.0 * (sl + 0.5 * sd) / max(len(sub), 1), 2),
        }

    all_rnds = [int(r["terminal_round"]) for r in recs]
    exp_win_rnds = [int(r["terminal_round"]) for r in recs if r["outcome"] == "W"]
    dfa_win_rnds = [int(r["terminal_round"]) for r in recs if r["outcome"] == "L"]

    send_all: collections.Counter = collections.Counter()
    send_exp_win: collections.Counter = collections.Counter()
    bb_all = 0
    tb_all = 0
    bb_win = 0
    tb_win = 0
    for r in recs:
        ac = r["act_counts"]
        bb_all += int(ac[IDX_BB])
        tb_all += int(ac[IDX_TB])
        for idx in SEND_INDICES:
            if ac[idx] > 0:
                send_all[SPATIAL_ACTION_NAMES[idx]] += int(ac[idx])
        if r["outcome"] == "W":
            bb_win += int(ac[IDX_BB])
            tb_win += int(ac[IDX_TB])
            for idx in SEND_INDICES:
                if ac[idx] > 0:
                    send_exp_win[SPATIAL_ACTION_NAMES[idx]] += int(ac[idx])

    top_sends_all = [[k, round(v / max(n, 1), 2)] for k, v in send_all.most_common(8)]
    top_sends_win = (
        [[k, round(v / max(exp_w, 1), 2)] for k, v in send_exp_win.most_common(8)]
        if exp_w > 0
        else []
    )
    r18_plus_games = sum(1 for x in all_rnds if x >= 18)
    r18_plus_exp_wins = sum(1 for x in exp_win_rnds if x >= 18)
    rush_lt18_exp_wins = exp_w - r18_plus_exp_wins

    return {
        "label": label,
        "exploiter_ckpt": str(ckpt_path).replace("\\", "/"),
        "exploiter_sha256": sha256_file(str(ckpt_path)),
        "n_games": n,
        "exp_wins": exp_w,
        "draws": draws,
        "dfa_wins": dfa_w,
        "exp_wdl": f"{exp_w}-{draws}-{dfa_w}",
        "dfa_wdl": f"{dfa_w}-{draws}-{exp_w}",
        "exp_score_pct": boot_exp["score_pct"],
        "exp_ci95_pct": [boot_exp["ci95_lo_pct"], boot_exp["ci95_hi_pct"]],
        "dfa_score_pct": boot_dfa["score_pct"],
        "dfa_ci95_pct": [boot_dfa["ci95_lo_pct"], boot_dfa["ci95_hi_pct"]],
        "exp_p0": _seat(0),
        "exp_p1": _seat(1),
        "avg_terminal_round": round(float(np.mean(all_rnds)), 2),
        "med_terminal_round": round(float(np.median(all_rnds)), 1),
        "avg_exp_win_round": round(float(np.mean(exp_win_rnds)), 2) if exp_win_rnds else None,
        "med_exp_win_round": round(float(np.median(exp_win_rnds)), 1) if exp_win_rnds else None,
        "avg_dfa_win_round": round(float(np.mean(dfa_win_rnds)), 2) if dfa_win_rnds else None,
        "med_dfa_win_round": round(float(np.median(dfa_win_rnds)), 1) if dfa_win_rnds else None,
        "terminal_round_hist": {str(k): int(v) for k, v in sorted(collections.Counter(all_rnds).items())},
        "exp_win_round_hist": {str(k): int(v) for k, v in sorted(collections.Counter(exp_win_rnds).items())},
        "dfa_win_round_hist": {str(k): int(v) for k, v in sorted(collections.Counter(dfa_win_rnds).items())},
        "r18_plus_games_pct": round(100.0 * r18_plus_games / max(n, 1), 2),
        "rush_lt18_exp_wins": int(rush_lt18_exp_wins),
        "rush_lt18_exp_pct_of_games": round(100.0 * rush_lt18_exp_wins / max(n, 1), 2),
        "exp_bb_per_game": round(bb_all / max(n, 1), 2),
        "exp_tb_per_game": round(tb_all / max(n, 1), 2),
        "exp_bb_per_win": round(bb_win / max(exp_w, 1), 2) if exp_w > 0 else 0.0,
        "exp_tb_per_win": round(tb_win / max(exp_w, 1), 2) if exp_w > 0 else 0.0,
        "top_sends_per_game": top_sends_all,
        "top_sends_per_exp_win": top_sends_win,
    }


def _render_md(report: Dict[str, Any]) -> str:
    p = report["provenance"]
    lines = [
        "# Phase 0.3 Probe — R13 Parity Proof (Patched `DFAReferenceController`, R1 -> Terminal, Zero State Edits)",
        "",
        f"- **Generated (UTC):** `{p['timestamp_utc']}`",
        f"- **Git Rev:** `{p['git_rev']}`",
        f"- **Verified `sim_hash`:** `{p['sim_hash']}` (zero changes to `crates/btdb-sim/`, `crates/btdb-py/`, `data/*.toml`)",
        f"- **Protocol:** R1 -> terminal with ZERO state edits | `{p['n_seeds']}` fresh seeds (`{p['seed_base']}..{p['seed_base'] + p['n_seeds'] - 1}`) x 2 seats = `{p['games_per_matchup']}` mirrored games/matchup | native `T=1.0/stoch` | `sim2real=True` | stateless per-env RNG | paired-by-seed bootstrap 95% CIs (`{BOOT_RESAMPLES}` resamples).",
        f"- **Patched 4 Defense Bugs in `scripts/test_dfa_feasibility.py` (`DFAReferenceController`):**",
        "  1. Stop dumping all 3 Red Hot Spikes on R4 spaced eco (`rbe_75 >= 10.0`).",
        "  2. Stop burning all 3 Tower Boosts on R6–R12 spaced eco (`rbe_55 >= 18.0`).",
        "  3. Recognize layer-8 Zebras (not only layer >= 9) and opponent Bloon Boost in R13 rush checks.",
        "  4. Allow selling Farms/Plantations during a genuine R13 Zebra/Rainbow rush for 2nd `4-2` Jugg / `1-3` ODS / `0-4` SMFC + Trip Darts.",
        f"- **Per-Game JSONL:** `logs/phase0_probes/r13_parity_games.jsonl`",
        "",
        "## 1. Mirrored Evaluation Scorecard (400 Games/Matchup, Native `T=1.0/stoch`, Zero State Edits)",
        "",
        "| Exploiter vs Patched `DFAReferenceController` | Exploiter W-D-L | Exploiter Score `(W+0.5D)/N` [95% CI] | DFA Score `(W+0.5D)/N` [95% CI] | Exp P0 / P1 | Avg / Med Term R | Pre-R18 Rush Wins | Top Sends / Game |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for key, m in report["matchups"].items():
        ts = ", ".join(f"{k.replace('Send_', '')}:{v:.1f}" for k, v in m["top_sends_per_game"][:4])
        lines.append(
            f"| `{key}` | `{m['exp_wdl']}` | **{m['exp_score_pct']:.2f}%** [{m['exp_ci95_pct'][0]:.2f}%, {m['exp_ci95_pct'][1]:.2f}%] | "
            f"**{m['dfa_score_pct']:.2f}%** [{m['dfa_ci95_pct'][0]:.2f}%, {m['dfa_ci95_pct'][1]:.2f}%] | "
            f"{m['exp_p0']['exp_score_pct']:.1f}% ({m['exp_p0']['exp_wdl']}) / {m['exp_p1']['exp_score_pct']:.1f}% ({m['exp_p1']['exp_wdl']}) | "
            f"R{m['avg_terminal_round']:.2f} / R{m['med_terminal_round']:.0f} | "
            f"{m['rush_lt18_exp_wins']}/{m['n_games']} ({m['rush_lt18_exp_pct_of_games']:.1f}%) | `{ts}` |"
        )

    lines += ["", "## 2. Round Histograms & Send Telemetry", ""]
    for key, m in report["matchups"].items():
        lines += [
            f"### `{key}` (`{m['exploiter_ckpt']}`)",
            f"- **All Terminal Rounds:** `{m['terminal_round_hist']}`",
            f"- **Exploiter Win Rounds:** `{m['exp_win_round_hist']}`",
            f"- **Patched DFA Win Rounds:** `{m['dfa_win_round_hist']}`",
            f"- **Exploiter BB/g & TB/g:** `BB={m['exp_bb_per_game']:.2f}`, `TB={m['exp_tb_per_game']:.2f}` (per win: `BB={m['exp_bb_per_win']:.2f}`, `TB={m['exp_tb_per_win']:.2f}`)",
            f"- **Top Sends / Game:** `{m['top_sends_per_game']}`",
            f"- **Top Sends / Exploiter Win:** `{m['top_sends_per_exp_win']}`",
            "",
        ]
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 0.3 R13 Parity Proof Eval")
    ap.add_argument("--seed-base", type=int, default=SEED_BASE)
    ap.add_argument("--n-seeds", type=int, default=N_SEEDS)
    ap.add_argument("--frozen-only", action="store_true")
    ap.add_argument("--fresh-ckpt", default="checkpoints_phase0/exp_vs_patched_dfa_ref/spatial_latest.pt")
    args = ap.parse_args()

    t0 = time.perf_counter()
    sim_hash_val = str(btdb_env.sim_hash(DATA_DIR, [MAP_PATH]))
    if sim_hash_val != EXPECTED_SIM_HASH:
        raise RuntimeError(f"sim_hash mismatch: got {sim_hash_val}, expected {EXPECTED_SIM_HASH}")
    print(f"[PROBE 0.3] sim_hash VERIFIED = {sim_hash_val}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    s2r_mask = build_sim2real_obs_mask(V4_OBS_DIM, device, amp_dtype)
    bit_masks_64 = _make_bit_masks_64(device)

    probe_env = btdb_env.VecOffsideEnv(DATA_DIR, 1, FRAME_SKIP, MAX_TICKS, 0, 0.0, False, [MAP_PATH], 0, True, False, 1)
    sp_tab = torch.from_numpy(probe_env.map_spatial_table()).to(device, dtype=amp_dtype)
    cf_probe, cxy_probe = probe_env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
    cf_map0 = cf_probe[0].copy()
    role_prio = build_oracle_role_priority(MAP_PATH, DATA_DIR, cxy_probe[0], cf_map0)
    del probe_env

    eval_targets: List[Tuple[str, Path]] = [
        ("frozen_exp_vs_dfa_ref", REPO_ROOT / "checkpoints_sanity/exp_vs_dfa_ref/spatial_latest.pt"),
    ]
    if not args.frozen_only:
        eval_targets.append(("fresh_exp_vs_patched_dfa_ref", REPO_ROOT / args.fresh_ckpt))

    all_games_rows: List[Dict[str, Any]] = []
    matchups_out: Dict[str, Any] = {}

    for idx_t, (label, ckpt_path) in enumerate(eval_targets, start=1):
        tm = time.perf_counter()
        model, ck = load_spatial_model(
            str(ckpt_path), device, expected_sim_hash=sim_hash_val, allow_hash_mismatch=False
        )
        assert bool(ck.get("sim2real", False)), f"Expected sim2real=True in {ckpt_path}"
        model = model.to(device=device, dtype=amp_dtype).eval()
        if device.type == "cuda":
            model.gru.flatten_parameters()
        with torch.no_grad():
            k_table = model.encode_coarse_table(sp_tab)

        recs: List[Dict[str, Any]] = []
        for seat in (0, 1):
            seat_recs = _eval_seat_batch(
                model=model,
                k_table=k_table,
                s2r_mask=s2r_mask,
                bit_masks_64=bit_masks_64,
                role_prio=role_prio,
                cf_map0=cf_map0,
                seat=seat,
                seed_base=int(args.seed_base),
                n_seeds=int(args.n_seeds),
                type_temp=1.0,
                spatial_temp=1.0,
                data_dir=DATA_DIR,
                map_path=MAP_PATH,
                frame_skip=FRAME_SKIP,
                max_ticks=MAX_TICKS,
                device=device,
                amp_dtype=amp_dtype,
            )
            recs.extend(seat_recs)

        summ = _summarize_matchup(label, ckpt_path, recs, boot_seed=20265000 + idx_t * 10)
        matchups_out[label] = summ

        for r in recs:
            ac = r["act_counts"]
            sends = {SPATIAL_ACTION_NAMES[k]: int(ac[k]) for k in SEND_INDICES if ac[k] > 0}
            all_games_rows.append({
                "matchup": label,
                "seed": int(r["seed"]),
                "seat_exp": int(r["seat"]),
                "outcome_exp": r["outcome"],
                "score_exp": float(r["score"]),
                "terminal_round": int(r["terminal_round"]),
                "bb_exp": int(ac[IDX_BB]),
                "tb_exp": int(ac[IDX_TB]),
                "sends_exp": sends,
            })

        print(
            f"[PROBE 0.3] {label:32s} | Exp W-D-L={summ['exp_wdl']} "
            f"ExpScore={summ['exp_score_pct']:.2f}% [{summ['exp_ci95_pct'][0]:.2f}%, {summ['exp_ci95_pct'][1]:.2f}%] | "
            f"DFAScore={summ['dfa_score_pct']:.2f}% | avgR={summ['avg_terminal_round']:.2f} "
            f"rush<18={summ['rush_lt18_exp_wins']}/{summ['n_games']} ({time.perf_counter() - tm:.1f}s)",
            flush=True,
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jsonl_path = OUT_DIR / "r13_parity_games.jsonl"
    with open(jsonl_path, "w", encoding="utf-8") as fh:
        for row in all_games_rows:
            fh.write(json.dumps(row) + "\n")

    report = {
        "provenance": {
            "timestamp_utc": _utc_now(),
            "git_rev": git_short_rev(),
            "sim_hash": sim_hash_val,
            "seed_base": int(args.seed_base),
            "n_seeds": int(args.n_seeds),
            "games_per_matchup": int(args.n_seeds * 2),
            "wall_s": round(time.perf_counter() - t0, 2),
            "games_jsonl": str(jsonl_path).replace("\\", "/"),
        },
        "matchups": matchups_out,
    }
    json_path = OUT_DIR / "r13_parity_report.json"
    md_path = OUT_DIR / "r13_parity_report.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(_render_md(report), encoding="utf-8")
    print(f"[PROBE 0.3] Done in {time.perf_counter() - t0:.1f}s -> {jsonl_path}, {json_path}, {md_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
