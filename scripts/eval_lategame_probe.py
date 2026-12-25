"""
Gate 4 Stage 4.2 — Late-Game R20-R32 Survival & Micro Stress Probe (`scripts/eval_lategame_probe.py`).

Evaluates v4 Spatial checkpoints starting directly from verified R20-R30 snapshots in a
`BTDBARCHv1` fork archive (`data/fork_archives/offside_dfa_r15_35_v3.btdbarch`), measuring:
  - Mirror-balanced R20+ H2H Win Rate (Wilson 95% CI, P0/P1 split)
  - Survival Round distribution (Mean / Median / Max, % reaching R25+, R28+, R30+)
  - Late-game macro/micro usage: Ground Zero (`ActGZ`), SMFC (`ActSMFC`), Farm P1/BRF (`UpgFarmP1`),
    Ace P2/GZ buy (`PlaceAce`, `UpgAceP2`), SellFarm, SellAce (GZ buy-sell micro), Tower/Bloon Boosts,
    and MOAB-class sends (`MOAB/FCMOAB/BFB/FCBFB/ZOMG/FCZOMG`).
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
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
    OBS_GLOBAL_DIM,
    SPATIAL_NUM_TYPES,
    V4_OBS_DIM,
    V4_P1_COMPACT_DIM,
    _make_bit_masks_64,
    _make_v4_swap_cols,
    reconstruct_v4_p1_from_compact,
    act_spatial_batch,
    apply_sim2real_obs_mask,
    build_sim2real_obs_mask,
    load_spatial_model,
)
from scripts.build_fork_archive import load_fork_archive
from scripts.eval_spatial_scoreboard import wilson_ci


def _empty_telemetry() -> Dict[str, List[float]]:
    return {
        "gz_act": [],
        "smfc_act": [],
        "upg_farm_p1": [],
        "place_farm": [],
        "place_ace": [],
        "upg_ace_p2": [],
        "sell_farm": [],
        "sell_ace": [],
        "moab_sends": [],
        "tower_boost": [],
        "bloon_boost": [],
        "brf_max": [],
        "gz_max": [],
        "smfc_max": [],
    }


def _count_late_towers_from_obs(obs_bf16_u16: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Counts own BRFs (4-x Farm), GZs (x-4 Ace), and SMFCs (x-4 Dart) directly from V4 obs_p0 [220:508]
    (24 tower slots x 12 features: [0]=present, [1]=is_dart, [2]=is_farm, [3]=is_ace, [6]=p1/4, [7]=p2/4).
    """
    t = torch.from_numpy(obs_bf16_u16[:, 220:508]).view(torch.bfloat16).float().numpy().reshape(-1, 24, 12)
    pres = t[:, :, 0] > 0.5
    is_dart = pres & (t[:, :, 1] > 0.5)
    is_farm = pres & (t[:, :, 2] > 0.5)
    is_ace = pres & (t[:, :, 3] > 0.5)
    p1_t4 = t[:, :, 6] > 0.90
    p2_t4 = t[:, :, 7] > 0.90
    n_brf = (is_farm & p1_t4).sum(axis=1)
    n_gz = (is_ace & p2_t4).sum(axis=1)
    n_smfc = (is_dart & p2_t4).sum(axis=1)
    return n_brf, n_gz, n_smfc


@torch.no_grad()
def run_forked_h2h_half(
    model_a: Any,
    model_b: Any,
    s2r_a: Optional[torch.Tensor],
    s2r_b: Optional[torch.Tensor],
    snaps: List[Any],
    data_dir: str,
    map_paths: List[str],
    frame_skip: int,
    max_ticks: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    seed: int,
    batch_size: int = 128,
) -> Dict[str, Any]:
    """Runs `len(snaps)` games with `model_a` as P0 and `model_b` as P1 starting from each snapshot."""
    n_total = len(snaps)
    bit_masks_64 = _make_bit_masks_64(device)
    swap_cols = _make_v4_swap_cols(device)

    wins_a = 0
    draws = 0
    wins_b = 0
    end_rounds: List[int] = []
    start_rounds: List[int] = []
    telem_a = _empty_telemetry()
    telem_b = _empty_telemetry()

    for off in range(0, n_total, batch_size):
        chunk = snaps[off : off + batch_size]
        B = len(chunk)
        env = btdb_env.VecOffsideEnv(
            data_dir, B, frame_skip, max_ticks, 0, 0.0, False, map_paths, 0, True, False, seed + off
        )
        sp_table = torch.from_numpy(env.map_spatial_table()).to(device, dtype=amp_dtype)
        k_a = model_a.encode_coarse_table(sp_table)
        k_b = model_b.encode_coarse_table(sp_table)

        obs0 = np.empty((B, V4_OBS_DIM), dtype=np.uint16)
        tm0 = np.empty((B, SPATIAL_NUM_TYPES), dtype=np.bool_)
        obs1_c = np.empty((B, V4_P1_COMPACT_DIM), dtype=np.uint16)
        tm1 = np.empty((B, SPATIAL_NUM_TYPES), dtype=np.bool_)
        mids = np.empty((B,), dtype=np.int64)
        rew = np.empty((B,), dtype=np.float32)
        done = np.empty((B,), dtype=np.float32)
        rnd = np.empty((B,), dtype=np.int32)
        win = np.empty((B,), dtype=np.int32)

        env.reset_spatial_into_bf16(obs0, tm0, None, obs_p1=obs1_c, type_mask_p1=tm1, map_ids=mids)
        for i, sn in enumerate(chunk):
            env.restore_env(i, sn)
        # Re-extract obs/masks after restore by doing a 0-step? Better: use snapshot_env_round + extract!
        # Wait: step_spatial_into_bf16 runs frame_skip ticks; to read obs immediately after restore_env,
        # let's check if reset isn't needed and we take 1 Noop burn-in step or extract directly.
        z0 = np.zeros((B,), dtype=np.int64)
        env.step_spatial_into_bf16(
            z0, z0, z0, z0, z0, z0,
            obs0, tm0, None, rew, done, rnd, win,
            obs_p1=obs1_c, type_mask_p1=tm1, map_ids=mids,
        )
        # Restore again for any slot that somehow finished on that single frame (unlikely)
        # Actually step 0 with Noop advances only 6 ticks (0.3s) and populates obs0/tm0/obs1_c/tm1 cleanly!
        chunk_start_r = [int(sn.round) for sn in chunk]

        h_a = model_a.init_hidden(B, device, dtype=amp_dtype)
        h_b = model_b.init_hidden(B, device, dtype=amp_dtype)
        o1_full = torch.empty((B, V4_OBS_DIM), dtype=amp_dtype, device=device)

        finished = done > 0.5
        # Handle any instant terminal (should be 0)
        for i in np.flatnonzero(finished):
            end_rounds.append(int(rnd[i]))
            start_rounds.append(chunk_start_r[i])
            if win[i] > 0:
                wins_a += 1
            elif win[i] < 0:
                wins_b += 1
            else:
                draws += 1

        cnt_a = {k: np.zeros(B, dtype=np.float32) for k in telem_a}
        cnt_b = {k: np.zeros(B, dtype=np.float32) for k in telem_b}

        max_steps = (max_ticks // frame_skip) + 10
        for _ in range(max_steps):
            if finished.all():
                break

            o0_raw = torch.from_numpy(obs0).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
            o1_g28 = torch.from_numpy(obs1_c).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
            reconstruct_v4_p1_from_compact(o0_raw, o1_g28, swap_cols, out=o1_full)

            o0_act = apply_sim2real_obs_mask(o0_raw, s2r_a) if s2r_a is not None else o0_raw
            o1_act = apply_sim2real_obs_mask(o1_full, s2r_b) if s2r_b is not None else o1_full
            tm0_g = torch.from_numpy(tm0).to(device, non_blocking=True)
            tm1_g = torch.from_numpy(tm1).to(device, non_blocking=True)
            mi_g = torch.from_numpy(mids).to(device, non_blocking=True)

            at0, ac0, af0, _, _, _, _, _, h_a, _, _ = act_spatial_batch(
                model_a, env, 0, None, o0_act, tm0_g, None, mi_g, k_a, h_a, bit_masks_64,
                greedy=False, amp_dtype=amp_dtype,
            )
            at1, ac1, af1, _, _, _, _, _, h_b, _, _ = act_spatial_batch(
                model_b, env, 1, None, o1_act, tm1_g, None, mi_g, k_b, h_b, bit_masks_64,
                greedy=False, amp_dtype=amp_dtype,
            )

            # Track active-game action & tower telemetry
            active = ~finished
            if active.any():
                # P0 (model_a)
                cnt_a["gz_act"] += active & (at0 == 15)
                cnt_a["smfc_act"] += active & (at0 == 14)
                cnt_a["upg_farm_p1"] += active & (at0 == 6)
                cnt_a["place_farm"] += active & (at0 == 2)
                cnt_a["place_ace"] += active & (at0 == 3)
                cnt_a["upg_ace_p2"] += active & (at0 == 9)
                cnt_a["sell_farm"] += active & (at0 == 10)
                cnt_a["sell_ace"] += active & (at0 == 43)
                cnt_a["moab_sends"] += active & (at0 >= 35) & (at0 <= 40)
                cnt_a["tower_boost"] += active & (at0 == 16)
                cnt_a["bloon_boost"] += active & (at0 == 17)
                # P1 (model_b)
                cnt_b["gz_act"] += active & (at1 == 15)
                cnt_b["smfc_act"] += active & (at1 == 14)
                cnt_b["upg_farm_p1"] += active & (at1 == 6)
                cnt_b["place_farm"] += active & (at1 == 2)
                cnt_b["place_ace"] += active & (at1 == 3)
                cnt_b["upg_ace_p2"] += active & (at1 == 9)
                cnt_b["sell_farm"] += active & (at1 == 10)
                cnt_b["sell_ace"] += active & (at1 == 43)
                cnt_b["moab_sends"] += active & (at1 >= 35) & (at1 <= 40)
                cnt_b["tower_boost"] += active & (at1 == 16)
                cnt_b["bloon_boost"] += active & (at1 == 17)

                brf0, gz0, smfc0 = _count_late_towers_from_obs(obs0)
                # P1's own towers live in obs0[:, 508:796]!
                obs_p1_tw = np.zeros_like(obs0)
                obs_p1_tw[:, 220:508] = obs0[:, 508:796]
                brf1, gz1, smfc1 = _count_late_towers_from_obs(obs_p1_tw)
                cnt_a["brf_max"] = np.where(active, np.maximum(cnt_a["brf_max"], brf0), cnt_a["brf_max"])
                cnt_a["gz_max"] = np.where(active, np.maximum(cnt_a["gz_max"], gz0), cnt_a["gz_max"])
                cnt_a["smfc_max"] = np.where(active, np.maximum(cnt_a["smfc_max"], smfc0), cnt_a["smfc_max"])
                cnt_b["brf_max"] = np.where(active, np.maximum(cnt_b["brf_max"], brf1), cnt_b["brf_max"])
                cnt_b["gz_max"] = np.where(active, np.maximum(cnt_b["gz_max"], gz1), cnt_b["gz_max"])
                cnt_b["smfc_max"] = np.where(active, np.maximum(cnt_b["smfc_max"], smfc1), cnt_b["smfc_max"])

            env.step_spatial_into_bf16(
                at0, ac0, af0, at1, ac1, af1,
                obs0, tm0, None, rew, done, rnd, win,
                obs_p1=obs1_c, type_mask_p1=tm1, map_ids=mids,
            )

            just_done = (done > 0.5) & (~finished)
            if just_done.any():
                for i in np.flatnonzero(just_done):
                    finished[i] = True
                    end_rounds.append(int(rnd[i]))
                    start_rounds.append(chunk_start_r[i])
                    if win[i] > 0:
                        wins_a += 1
                    elif win[i] < 0:
                        wins_b += 1
                    else:
                        draws += 1
                    for k in telem_a:
                        telem_a[k].append(float(cnt_a[k][i]))
                        telem_b[k].append(float(cnt_b[k][i]))
                d_gpu = torch.from_numpy(done > 0.5).to(device)
                h_a[:, d_gpu, :] = 0.0
                h_b[:, d_gpu, :] = 0.0

    return {
        "wins_a": wins_a,
        "draws": draws,
        "wins_b": wins_b,
        "completed": wins_a + draws + wins_b,
        "end_rounds": end_rounds,
        "start_rounds": start_rounds,
        "telem_a": telem_a,
        "telem_b": telem_b,
    }


def _summarize_telem(t: Dict[str, List[float]]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k, v in t.items():
        arr = np.asarray(v, dtype=np.float64)
        out[k] = round(float(arr.mean()), 3) if arr.size > 0 else 0.0
        if k in ("gz_act", "smfc_act", "brf_max", "gz_max", "smfc_max"):
            out[k + "_pct_games"] = round(100.0 * float((arr > 0.5).mean()), 1) if arr.size > 0 else 0.0
    return out


def eval_pair_mirror(
    name_a: str,
    model_a: Any,
    s2r_a: Optional[torch.Tensor],
    name_b: str,
    model_b: Any,
    s2r_b: Optional[torch.Tensor],
    snaps: List[Any],
    data_dir: str,
    map_paths: List[str],
    frame_skip: int,
    max_ticks: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    seed: int,
) -> Dict[str, Any]:
    r_ab = run_forked_h2h_half(
        model_a, model_b, s2r_a, s2r_b, snaps, data_dir, map_paths, frame_skip, max_ticks, device, amp_dtype, seed
    )
    r_ba = run_forked_h2h_half(
        model_b, model_a, s2r_b, s2r_a, snaps, data_dir, map_paths, frame_skip, max_ticks, device, amp_dtype, seed + 7777
    )
    a_wins = r_ab["wins_a"] + r_ba["wins_b"]
    b_wins = r_ab["wins_b"] + r_ba["wins_a"]
    draws = r_ab["draws"] + r_ba["draws"]
    comp = a_wins + draws + b_wins
    wr, lo, hi = wilson_ci(a_wins + 0.5 * draws, comp)
    p0_wr = 100.0 * (r_ab["wins_a"] + 0.5 * r_ab["draws"]) / max(r_ab["completed"], 1)
    p1_wr = 100.0 * (r_ba["wins_b"] + 0.5 * r_ba["draws"]) / max(r_ba["completed"], 1)

    end_r = np.asarray(r_ab["end_rounds"] + r_ba["end_rounds"], dtype=np.float64)
    st_r = np.asarray(r_ab["start_rounds"] + r_ba["start_rounds"], dtype=np.float64)
    delta_r = end_r - st_r

    merged_a = {k: r_ab["telem_a"][k] + r_ba["telem_b"][k] for k in r_ab["telem_a"]}
    merged_b = {k: r_ab["telem_b"][k] + r_ba["telem_a"][k] for k in r_ab["telem_b"]}

    return {
        "pair": f"{name_a} vs {name_b}",
        "a": name_a,
        "b": name_b,
        "completed": comp,
        "a_wins": a_wins,
        "draws": draws,
        "b_wins": b_wins,
        "a_wr_pct": round(100.0 * wr, 2),
        "ci_lo_pct": round(100.0 * lo, 2),
        "ci_hi_pct": round(100.0 * hi, 2),
        "a_p0_wr_pct": round(p0_wr, 2),
        "a_p1_wr_pct": round(p1_wr, 2),
        "avg_start_round": round(float(st_r.mean()), 2),
        "avg_end_round": round(float(end_r.mean()), 2),
        "median_end_round": round(float(np.median(end_r)), 1),
        "max_end_round": int(end_r.max()) if end_r.size > 0 else 0,
        "avg_rounds_survived": round(float(delta_r.mean()), 2),
        "r25_plus_pct": round(100.0 * float((end_r >= 25.0).mean()), 1),
        "r28_plus_pct": round(100.0 * float((end_r >= 28.0).mean()), 1),
        "r30_plus_pct": round(100.0 * float((end_r >= 30.0).mean()), 1),
        "telemetry_a": _summarize_telem(merged_a),
        "telemetry_b": _summarize_telem(merged_b),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Gate 4 Late-Game R20-R32 Survival Stress Probe")
    p.add_argument("--archive", default="data/fork_archives/offside_dfa_r15_35_v3.btdbarch")
    p.add_argument("--min-round", type=int, default=20)
    p.add_argument("--max-round", type=int, default=30)
    p.add_argument("--num-states", type=int, default=200, help="Unique R20-R30 states sampled (2x games per mirror pair)")
    p.add_argument("--champ-v2", required=True)
    p.add_argument("--champ-r1", required=True)
    p.add_argument("--g3b-s303", default="checkpoints_gate3b/v4_s303/spatial_latest.pt")
    p.add_argument("--label-a", default="v4_champ_v2")
    p.add_argument("--label-b", default="v4_champ_r1")
    p.add_argument("--label-c", default="g3b_v4_s303")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--map-path", default="data/maps/offside.toml")
    p.add_argument("--frame-skip", type=int, default=6)
    p.add_argument("--max-ticks", type=int, default=30000)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--out-md", default="logs/gate4_champion/lategame_probe.md")
    p.add_argument("--out-json", default="logs/gate4_champion/lategame_probe.json")
    args = p.parse_args(argv)

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    map_paths = [args.map_path]
    sim_hash_val = str(btdb_env.sim_hash(args.data_dir, map_paths))

    snaps_all, hdr = load_fork_archive(
        args.archive, expected_sim_hash=sim_hash_val, min_round=args.min_round, max_round=args.max_round
    )
    rng = np.random.default_rng(args.seed)
    n_use = min(len(snaps_all), int(args.num_states))
    sel_idx = rng.choice(len(snaps_all), size=n_use, replace=False)
    snaps = [snaps_all[int(i)] for i in sel_idx]
    r_vals = [int(s.round) for s in snaps]

    def _load(path_str: str):
        m, ck = load_spatial_model(path_str, device, expected_sim_hash=sim_hash_val)
        m = m.to(device=device, dtype=amp_dtype).eval()
        if device.type == "cuda":
            m.gru.flatten_parameters()
        s2r = build_sim2real_obs_mask(V4_OBS_DIM, device, amp_dtype) if bool(ck.get("sim2real", False)) else None
        return m, s2r

    m_v2, s_v2 = _load(args.champ_v2)
    m_r1, s_r1 = _load(args.champ_r1)
    m_s303, s_s303 = _load(args.g3b_s303)

    pairs_res = [
        eval_pair_mirror(
            args.label_a, m_v2, s_v2, args.label_b, m_r1, s_r1,
            snaps, args.data_dir, map_paths, args.frame_skip, args.max_ticks, device, amp_dtype, args.seed + 101,
        ),
        eval_pair_mirror(
            args.label_a, m_v2, s_v2, args.label_c, m_s303, s_s303,
            snaps, args.data_dir, map_paths, args.frame_skip, args.max_ticks, device, amp_dtype, args.seed + 202,
        ),
        eval_pair_mirror(
            args.label_b, m_r1, s_r1, args.label_c, m_s303, s_s303,
            snaps, args.data_dir, map_paths, args.frame_skip, args.max_ticks, device, amp_dtype, args.seed + 303,
        ),
    ]

    elapsed = time.perf_counter() - t0
    report = {
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sim_hash": sim_hash_val,
        "archive": args.archive,
        "min_round": args.min_round,
        "max_round": args.max_round,
        "num_states_sampled": n_use,
        "start_round_mean": round(float(np.mean(r_vals)), 2),
        "elapsed_s": round(elapsed, 2),
        "pairs": pairs_res,
    }

    lines = [
        "# Gate 4 — Late-Game R20–R32 Survival & Micro Stress Probe",
        "",
        f"- **Archive:** `{args.archive}` (`R{args.min_round}–R{args.max_round}`, `{n_use}` unique states -> `{2*n_use}` mirror-balanced games/pair, avg start `R{report['start_round_mean']:.2f}`)",
        f"- **sim_hash:** `{sim_hash_val}`",
        f"- **Elapsed:** `{elapsed:.1f}s`",
        "",
        "## Mirror-Balanced R20–R30 H2H Win Rate & Survival Round",
        "",
        "| Matchup (A vs B) | A WR% [95% CI] | P0 / P1 WR% | W-D-L | Avg End R (Med / Max) | R25+% | R28+% | R30+% |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in pairs_res:
        lines.append(
            f"| **{r['pair']}** | **{r['a_wr_pct']:.1f}%** [{r['ci_lo_pct']:.1f}%, {r['ci_hi_pct']:.1f}%] | "
            f"{r['a_p0_wr_pct']:.1f}% / {r['a_p1_wr_pct']:.1f}% | {r['a_wins']}-{r['draws']}-{r['b_wins']} | "
            f"R{r['avg_end_round']:.2f} (R{r['median_end_round']:.0f} / R{r['max_end_round']}) | "
            f"{r['r25_plus_pct']:.1f}% | {r['r28_plus_pct']:.1f}% | {r['r30_plus_pct']:.1f}% |"
        )

    lines += [
        "",
        "## Late-Game Ability & Tower Micro Telemetry (Per-Game Averages)",
        "",
        "| Matchup | Side | GZ Act (%/g) | SMFC Act (%/g) | Max GZ (%/g) | Max SMFC (%/g) | Max BRF (%/g) | SellAce | SellFarm | MOAB+ Sends |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in pairs_res:
        for side_lbl, tk in ((r["a"], r["telemetry_a"]), (r["b"], r["telemetry_b"])):
            lines.append(
                f"| {r['pair']} | `{side_lbl}` | "
                f"{tk['gz_act']:.2f} ({tk['gz_act_pct_games']:.0f}%) | "
                f"{tk['smfc_act']:.2f} ({tk['smfc_act_pct_games']:.0f}%) | "
                f"{tk['gz_max']:.2f} ({tk['gz_max_pct_games']:.0f}%) | "
                f"{tk['smfc_max']:.2f} ({tk['smfc_max_pct_games']:.0f}%) | "
                f"{tk['brf_max']:.2f} ({tk['brf_max_pct_games']:.0f}%) | "
                f"{tk['sell_ace']:.2f} | {tk['sell_farm']:.2f} | {tk['moab_sends']:.2f} |"
            )

    md = "\n".join(lines) + "\n"
    Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_md).write_text(md, encoding="utf-8")
    Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(md, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
