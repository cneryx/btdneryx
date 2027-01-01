"""
Phase-A Hard Red-Team & R35-R45 BRF/GZ Endurance Probe for `main_s16_search_v4.pt`
(`scripts/run_v4_redteam_and_endurance_probe.py`).

Part 1 (~2 min GPU) — R35-R45 BRF/GZ Endurance Mirror & Human-Proxy Stress Probe (max_ticks=42000):
  - Block A (192g: 64g/map x 3 maps): Pure-R1 mirror (`main_s16_search_v4` vs `main_s16_search_v4`,
    mode=0, max_ticks=42000) on bloon_circles, vortex, mondrian + harvests up to 200 live R30-R42
    mirror states where cash >= $14,000 or live ZOMG on screen.
  - Block B (192g, max_ticks=42000):
      * B1 (96g): `main_s16_search_v4` vs GrandmasterDfaBot (mode=21, 48g) & ProFarmBot (mode=5, 48g)
        from `data/fork_archives/multimap_long4_brf_gz_ready_train.btdbarch` (vortex + mondrian).
      * B2 (96g): Pure-R1 `main_s16_search_v4` vs GrandmasterDfaBot (mode=21) on bloon_circles
        with pre-R24 all-out restriction (`tm[:, 24:52] = False` whenever round < 24).
  - Block C (~10s): On harvested R30-R42 mirror states (plus B2 R30-R42 supplemental states if any)
    and Mondrian cash-ready snaps, logs P(3-0->4-0 BRF), P(4-x->4-2 BRF), P(0-3->0-4 GZ), raw
    `tower_ptr_logits(verb=P2)` for `{ace_03, dart, farm_sub, farm_brf}`, and critic
    `dV_net(3-0->4-0 BRF)` & `dV_net(0-3->0-4 GZ)`.

Part 2 (~44 min GPU) — 3 Dedicated Hard `mode=0` (512/512 Pure vs v4, ZERO Bots!) 400u Red-Team Exploiters:
  - Red-Team #1 (`off100_s3_rush`): Offside 100%, max_ticks=28000, init `offside_s18_rush_defender/ckpt_u500.pt`, seed=217001.
    Evaluates `{u100, u200, u300, u400}` on 200g mirrored Offside H2H (max_ticks=28000).
  - Red-Team #2 (`off100_s1_main`): Offside 100%, max_ticks=28000, init `main_s16_search_v4.pt` (`dpq=1 ltc=1`), seed=217002.
    Evaluates `{u100, u200, u300, u400}` on 200g mirrored Offside H2H (max_ticks=28000).
  - Red-Team #3 (`long4_endurance`): Vortex/Mondrian/Race Track/Marsh, max_ticks=42000, init `main_s15_search_v3.pt`
    (`dpq=1 ltc=1`), fork stages annealing `multimap_5map_brf_gz_ready_train.btdbarch` 0.20 -> 0.0 over u0..250, seed=217003.
    Evaluates `{u100, u200, u300, u400}` on 200g mirrored Long-4 H2H (max_ticks=42000) AND best iterate on
    160g mirrored Long-4 cash-ready forks (max_ticks=42000).
  - Saves `checkpoints_phase2_v4_redteam/{off100_s3_rush,off100_s1_main,long4_endurance}/best.pt` and prunes
    intermediate `ckpt_u*.pt` / `latest.pt` / `target_v4` cleanly.

Writes `logs/phase2_search_v4_redteam/summary.json`.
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

os.environ.setdefault("RAYON_NUM_THREADS", str(max(1, (os.cpu_count() or 12) - 1)))

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

PY_EXE = sys.executable

V4_CKPT_REL = "checkpoints_phase2_v4/main_s16_search_v4.pt"
RUSH_INIT_REL = "checkpoints_offside_farm_s18/offside_s18_rush_defender/ckpt_u500.pt"
V3_INIT_REL = "checkpoints_phase2_v3/main_s15_search_v3.pt"
LONG4_ARCHIVE_REL = "data/fork_archives/multimap_long4_brf_gz_ready_train.btdbarch"
FIVE_MAP_ARCHIVE_REL = "data/fork_archives/multimap_5map_brf_gz_ready_train.btdbarch"

BLOCK_A_MAPS: Tuple[str, ...] = (
    "data/maps/bloon_circles.toml",
    "data/maps/vortex.toml",
    "data/maps/mondrian.toml",
)
LONG4_MAPS: Tuple[str, ...] = (
    "data/maps/vortex.toml",
    "data/maps/mondrian.toml",
    "data/maps/race_track.toml",
    "data/maps/marsh.toml",
)
LONG4_SLUGS: Tuple[str, ...] = ("vortex", "mondrian", "race_track", "marsh")
OFFSIDE_MAP_REL = "data/maps/offside.toml"
BLOON_CIRCLES_MAP_REL = "data/maps/bloon_circles.toml"

ITERATES: Tuple[int, ...] = (100, 200, 300, 400)


def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _log(msg: str, log_file: Optional[Path] = None) -> None:
    line = f"[{_utc_now()}][V4RedTeam] {msg}"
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
    if proc.returncode != 0:
        tail = ""
        if log_path is not None and log_path.is_file():
            tail = "\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-30:])
        raise RuntimeError(f"Subprocess failed ({label}, rc={proc.returncode}): {' '.join(cmd)}\n{tail}")
    return round(time.perf_counter() - t0, 2)


def _parse_train_curve(log_path: Path) -> Dict[str, Any]:
    if not log_path.is_file():
        return {"points": [], "nan_lines": 0}
    txt = log_path.read_text(encoding="utf-8", errors="replace")
    pat = re.compile(r"upd=\s*(\d+)\s*\|.*?ep=\s*(\d+)\s+WR=\s*([0-9.]+)%\s+avgR=\s*([0-9.]+)")
    pts: List[Dict[str, Any]] = []
    nan_lines = 0
    for ln in txt.splitlines():
        low = ln.lower()
        if "nan" in low or "inf" in low:
            if not ("infinity" in low or "figinf" in low or "info" in low):
                if re.search(r"\b(nan|inf|-inf)\b", low):
                    nan_lines += 1
        m = pat.search(ln)
        if m:
            pts.append({
                "upd": int(m.group(1)),
                "ep": int(m.group(2)),
                "wr_pct": float(m.group(3)),
                "avg_r": float(m.group(4)),
            })
    sample = [p for p in pts if p["upd"] in (20, 50, 100, 150, 200, 250, 300, 350, 400)]
    peak = max(pts, key=lambda p: p["wr_pct"]) if pts else None
    return {
        "final_upd": pts[-1]["upd"] if pts else 0,
        "final_train_wr_pct": pts[-1]["wr_pct"] if pts else 0.0,
        "final_train_avg_r": pts[-1]["avg_r"] if pts else 0.0,
        "peak_train_wr_pct": peak["wr_pct"] if peak else 0.0,
        "peak_train_wr_upd": peak["upd"] if peak else 0,
        "sample": sample,
        "nan_lines": nan_lines,
    }


def _paired_bootstrap_ci(pair_scores: Sequence[float], *, n_boot: int = 5000, seed: int = 21799) -> Tuple[float, float]:
    arr = np.asarray(pair_scores, dtype=np.float64)
    n = int(arr.size)
    if n < 2:
        m = float(arr.mean()) if n == 1 else 0.5
        return m, m
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_boot), n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


# =============================================================================
# PART 1 WORKER: Blocks A, B1, B2, C (Runs in Dedicated GPU Subprocess)
# =============================================================================

def _extract_player_board_stats(obs_f32: np.ndarray) -> Dict[str, np.ndarray]:
    """
    Extracts own board tower counts, cash, and live ZOMG presence directly from `(B, 1102)` V5 obs.
    BloonKind::Zomg = 13 out of COUNT = 14 -> max_layer_norm = 14/14 = 1.0 (BFB is 13/14 = 0.9286).
    """
    from rl.train_v5 import NUM_TOWER_SLOTS, OWN_TOWERS_END, OWN_TOWERS_START, TOWER_FEAT_DIM

    B = obs_f32.shape[0]
    tw = obs_f32[:, OWN_TOWERS_START:OWN_TOWERS_END].reshape(B, NUM_TOWER_SLOTS, TOWER_FEAT_DIM)
    pres = tw[:, :, 0] > 0.5
    is_dart = pres & (tw[:, :, 1] > 0.5)
    is_farm = pres & (tw[:, :, 2] > 0.5)
    is_ace = pres & (tw[:, :, 3] > 0.5)
    p1 = np.rint(tw[:, :, 6] * 4.0).astype(np.int32)
    p2 = np.rint(tw[:, :, 7] * 4.0).astype(np.int32)

    n_30_plus = (is_farm & (p1 >= 3)).sum(axis=1).astype(np.int32)
    n_40_brf = (is_farm & (p1 >= 4)).sum(axis=1).astype(np.int32)
    n_42_brf = (is_farm & (p1 >= 4) & (p2 >= 2)).sum(axis=1).astype(np.int32)
    n_gz = (is_ace & (p2 >= 4)).sum(axis=1).astype(np.int32)
    n_smfc = (is_dart & (p2 >= 4)).sum(axis=1).astype(np.int32)
    has_ace = is_ace.any(axis=1)
    cash = np.maximum(0.0, np.exp(obs_f32[:, 7].astype(np.float64) * 12.0) - 1.0)

    # Own AI bloon hist [28..124) & own Sent bloon hist [802..898): 16 buckets x 6 feats, feat +2 is max_layer_norm
    ai_layers = obs_f32[:, 28:124].reshape(B, 16, 6)[:, :, 2]
    sent_layers = obs_f32[:, 802:898].reshape(B, 16, 6)[:, :, 2]
    has_zomg = (ai_layers.max(axis=1) > 0.96) | (sent_layers.max(axis=1) > 0.96)

    return {
        "n_30_plus": n_30_plus,
        "n_40_brf": n_40_brf,
        "n_42_brf": n_42_brf,
        "n_gz": n_gz,
        "n_smfc": n_smfc,
        "has_ace": has_ace,
        "cash": cash,
        "has_zomg": has_zomg,
        "is_dart": is_dart,
        "is_ace": is_ace,
        "p2": p2,
    }


def _summarize_endurance_arrays(
    *,
    rounds: Sequence[int],
    peak_30_plus: Sequence[int],
    peak_40_brf: Sequence[int],
    peak_42_brf: Sequence[int],
    gz_built: Sequence[int],
    peak_gz: Sequence[int],
    gz_abilities: Sequence[int],
    smfc_per_game: Sequence[int],
    peak_smfc: Sequence[int],
    smfc_abilities: Sequence[int],
    has_ace: Sequence[bool],
    peak_cash: Sequence[float],
    net_new_42_brf: Optional[Sequence[int]] = None,
    net_new_gz: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    r_arr = np.asarray(rounds, dtype=np.float64)
    p30 = np.asarray(peak_30_plus, dtype=np.float64)
    p40 = np.asarray(peak_40_brf, dtype=np.float64)
    p42 = np.asarray(peak_42_brf, dtype=np.float64)
    gzb = np.asarray(gz_built, dtype=np.float64)
    pgz = np.asarray(peak_gz, dtype=np.float64)
    gza = np.asarray(gz_abilities, dtype=np.float64)
    smfc = np.asarray(smfc_per_game, dtype=np.float64)
    psmfc = np.asarray(peak_smfc, dtype=np.float64)
    smfca = np.asarray(smfc_abilities, dtype=np.float64)
    ace = np.asarray(has_ace, dtype=np.float64)
    cash = np.asarray(peak_cash, dtype=np.float64)

    out: Dict[str, Any] = {
        "n_games": int(r_arr.size),
        "n_player_samples": int(p30.size),
        "avg_round": round(float(r_arr.mean()), 2) if r_arr.size else 0.0,
        "median_round": round(float(np.median(r_arr)), 1) if r_arr.size else 0.0,
        "p90_round": round(float(np.percentile(r_arr, 90)), 1) if r_arr.size else 0.0,
        "max_round": int(r_arr.max()) if r_arr.size else 0,
        "pct_r25_plus": round(100.0 * float((r_arr >= 25).mean()), 2) if r_arr.size else 0.0,
        "pct_r30_plus": round(100.0 * float((r_arr >= 30).mean()), 2) if r_arr.size else 0.0,
        "pct_r35_plus": round(100.0 * float((r_arr >= 35).mean()), 2) if r_arr.size else 0.0,
        "pct_r40_plus": round(100.0 * float((r_arr >= 40).mean()), 2) if r_arr.size else 0.0,
        "peak_30_plus": round(float(p30.mean()), 3) if p30.size else 0.0,
        "peak_40_brf": round(float(p40.mean()), 3) if p40.size else 0.0,
        "peak_42_brf": round(float(p42.mean()), 3) if p42.size else 0.0,
        "pct_games_with_40_brf": round(100.0 * float((p40 >= 1).mean()), 2) if p40.size else 0.0,
        "pct_games_with_42_brf": round(100.0 * float((p42 >= 1).mean()), 2) if p42.size else 0.0,
        "gz_built_per_game": round(float(gzb.mean()), 4) if gzb.size else 0.0,
        "peak_gz_per_game": round(float(pgz.mean()), 4) if pgz.size else 0.0,
        "gz_abilities_per_game": round(float(gza.mean()), 4) if gza.size else 0.0,
        "smfc_per_game": round(float(smfc.mean()), 3) if smfc.size else 0.0,
        "peak_smfc_towers": round(float(psmfc.mean()), 3) if psmfc.size else 0.0,
        "smfc_abilities_per_game": round(float(smfca.mean()), 3) if smfca.size else 0.0,
        "ace_pct": round(100.0 * float(ace.mean()), 2) if ace.size else 0.0,
        "peak_cash_mean": round(float(cash.mean()), 1) if cash.size else 0.0,
        "peak_cash_median": round(float(np.median(cash)), 1) if cash.size else 0.0,
        "peak_cash_p90": round(float(np.percentile(cash, 90)), 1) if cash.size else 0.0,
        "peak_cash_max": round(float(cash.max()), 1) if cash.size else 0.0,
    }
    if net_new_42_brf is not None:
        arr42 = np.asarray(net_new_42_brf, dtype=np.float64)
        out["net_new_42_brf_per_game"] = round(float(arr42.mean()), 4) if arr42.size else 0.0
    if net_new_gz is not None:
        arrgz = np.asarray(net_new_gz, dtype=np.float64)
        out["net_new_gz_per_game"] = round(float(arrgz.mean()), 4) if arrgz.size else 0.0
    return out


def run_part1_worker(job_json_path: Path) -> int:
    import btdb_env
    import torch
    from rl.cand_map_summary import build_cand_map_summary
    from rl.train_v5 import (
        NUM_TOWER_SLOTS,
        OWN_TOWERS_END,
        OWN_TOWERS_START,
        TOWER_FEAT_DIM,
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
    from scripts.build_fork_archive import load_fork_archive
    from scripts.eval_v5_scoreboard import wilson_ci
    from scripts.probe_stage10_critic_dv import (
        _bootstrap_mean_ci,
        _get_cash_from_obs,
        _recompute_own_farm_econ_tail,
        _set_cash_in_obs,
    )

    spec = json.loads(job_json_path.read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    data_dir = str(spec.get("data_dir", "data"))
    v4_ckpt = str(spec["v4_ckpt"])
    long4_arch = str(spec["long4_archive"])
    out_json = Path(spec["out_json"])
    log_file = Path(spec["log_file"]) if spec.get("log_file") else None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    model, ck_meta = load_v5_model(v4_ckpt, device, allow_hash_mismatch=True)
    model = model.to(device=device, dtype=torch.float32).eval()
    bm64 = _make_bit_masks_64(device)
    bm24 = _make_bit_masks_24(device)
    s2r_mask = build_sim2real_obs_mask(V5_OBS_DIM, device, torch.float32)

    _log(f"[Part1] Loaded {v4_ckpt} on {device} (dpq={getattr(model, 'decoupled_ptr_query', False)}, ltc={getattr(model, 'legal_target_cond', False)})", log_file)

    # =========================================================================
    # BLOCK A: 192g (64g/map x 3 maps) Pure-R1 Mirror Match (max_ticks=42000)
    # =========================================================================
    t_a0 = time.perf_counter()
    block_a_per_map: Dict[str, Any] = {}
    pooled_a: Dict[str, List[Any]] = {
        "rounds": [], "peak_30_plus": [], "peak_40_brf": [], "peak_42_brf": [],
        "gz_built": [], "peak_gz": [], "gz_abilities": [],
        "smfc_per_game": [], "peak_smfc": [], "smfc_abilities": [],
        "has_ace": [], "peak_cash": [],
    }
    harvested_mirror: List[Dict[str, Any]] = []
    mirror_harvest_cap_per_map = 70  # up to 200 total across 3 maps

    with torch.no_grad():
        for m_idx, mp in enumerate(BLOCK_A_MAPS):
            slug = Path(mp).stem
            B = 64
            env = btdb_env.VecOffsideEnv(
                data_dir, B, 6, 42000, 0, 0.0, False, [mp], 0, True, False, 217100 + m_idx * 101
            )
            env.set_disable_reserve(True)
            env.set_wait1_only(True)
            cf_np, cxy_np = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
            cf_g = torch.from_numpy(cf_np).to(device=device, dtype=torch.float32)
            cxy_g = torch.from_numpy(cxy_np).to(device=device, dtype=torch.float32)
            ms_g = build_cand_map_summary(cf_g).to(device=device, dtype=torch.float32)
            ok_g = model.encode_oracle_static_keys(cf_g)

            obs0 = np.empty((B, V5_OBS_DIM), dtype=np.uint16)
            tm0 = np.empty((B, V5_NUM_TYPES), dtype=np.bool_)
            pm0 = np.empty((B, V5_NUM_PTR_TYPES), dtype=np.uint32)
            pb0 = np.empty((B, 3, 2), dtype=np.uint64)
            obs1 = np.empty((B, V5_OBS_DIM), dtype=np.uint16)
            tm1 = np.empty((B, V5_NUM_TYPES), dtype=np.bool_)
            pm1 = np.empty((B, V5_NUM_PTR_TYPES), dtype=np.uint32)
            pb1 = np.empty((B, 3, 2), dtype=np.uint64)
            mids = np.zeros((B,), dtype=np.int64)
            rew = np.empty((B,), dtype=np.float32)
            done = np.empty((B,), dtype=np.float32)
            rnd = np.empty((B,), dtype=np.int32)
            win = np.empty((B,), dtype=np.int32)
            aw0 = np.ones((B,), dtype=np.uint8)
            dt0 = np.ones((B,), dtype=np.uint8)
            aw1 = np.ones((B,), dtype=np.uint8)
            dt1 = np.ones((B,), dtype=np.uint8)
            z_a2 = np.zeros((B,), dtype=np.int64)

            env.reset_v5_into_bf16(
                obs0, tm0, pm0, place_mode="oracle_ptr", cand_bits_p0=pb0,
                obs_p1=obs1, type_mask_p1=tm1, ptr_mask_p1=pm1, cand_bits_p1=pb1, map_ids=mids,
            )
            h0 = model.init_hidden(B, device, dtype=torch.float32)
            hc0 = model.init_critic_hidden(B, device, dtype=torch.float32)
            h1 = model.init_hidden(B, device, dtype=torch.float32)
            hc1 = model.init_critic_hidden(B, device, dtype=torch.float32)

            finished = np.zeros((B,), dtype=np.bool_)
            cur_rnd = np.ones((B,), dtype=np.int32)

            # Track per-seat stats across B games -> 2*B player samples
            p30 = [np.zeros(B, dtype=np.int32), np.zeros(B, dtype=np.int32)]
            p40 = [np.zeros(B, dtype=np.int32), np.zeros(B, dtype=np.int32)]
            p42 = [np.zeros(B, dtype=np.int32), np.zeros(B, dtype=np.int32)]
            pgz = [np.zeros(B, dtype=np.int32), np.zeros(B, dtype=np.int32)]
            prev_gz = [np.zeros(B, dtype=np.int32), np.zeros(B, dtype=np.int32)]
            gzb = [np.zeros(B, dtype=np.int32), np.zeros(B, dtype=np.int32)]
            gza = [np.zeros(B, dtype=np.int32), np.zeros(B, dtype=np.int32)]
            psmfc = [np.zeros(B, dtype=np.int32), np.zeros(B, dtype=np.int32)]
            smfca = [np.zeros(B, dtype=np.int32), np.zeros(B, dtype=np.int32)]
            hace = [np.zeros(B, dtype=np.bool_), np.zeros(B, dtype=np.bool_)]
            pcash = [np.zeros(B, dtype=np.float64), np.zeros(B, dtype=np.float64)]

            end_rounds_m: List[int] = []
            p0_wins_m, draws_m, p1_wins_m = 0, 0, 0
            map_harvest_cnt = 0
            last_cap_step = [np.full(B, -999, dtype=np.int32), np.full(B, -999, dtype=np.int32)]

            max_steps = 42000 // 6 + 32
            for st_i in range(max_steps):
                if finished.all():
                    break
                o0_f = (obs0.astype(np.uint32) << np.uint32(16)).view(np.float32)
                o1_f = (obs1.astype(np.uint32) << np.uint32(16)).view(np.float32)
                st0 = _extract_player_board_stats(o0_f)
                st1 = _extract_player_board_stats(o1_f)
                active = ~finished

                for seat, st in ((0, st0), (1, st1)):
                    p30[seat] = np.where(active, np.maximum(p30[seat], st["n_30_plus"]), p30[seat])
                    p40[seat] = np.where(active, np.maximum(p40[seat], st["n_40_brf"]), p40[seat])
                    p42[seat] = np.where(active, np.maximum(p42[seat], st["n_42_brf"]), p42[seat])
                    pgz[seat] = np.where(active, np.maximum(pgz[seat], st["n_gz"]), pgz[seat])
                    gzb[seat] = np.where(active, gzb[seat] + np.maximum(0, st["n_gz"] - prev_gz[seat]), gzb[seat])
                    prev_gz[seat] = np.where(active, st["n_gz"], prev_gz[seat])
                    psmfc[seat] = np.where(active, np.maximum(psmfc[seat], st["n_smfc"]), psmfc[seat])
                    hace[seat] = np.where(active, hace[seat] | st["has_ace"], hace[seat])
                    pcash[seat] = np.where(active, np.maximum(pcash[seat], st["cash"]), pcash[seat])

                # Harvest live R30-R42 mirror states (cash >= $14,000 or live ZOMG on screen) BEFORE stepping GRU
                if map_harvest_cnt < mirror_harvest_cap_per_map and len(harvested_mirror) < 200:
                    for seat, o_f, tm_s, pm_s, st, h_s, hc_s in (
                        (0, o0_f, tm0, pm0, st0, h0, hc0),
                        (1, o1_f, tm1, pm1, st1, h1, hc1),
                    ):
                        if map_harvest_cnt >= mirror_harvest_cap_per_map or len(harvested_mirror) >= 200:
                            break
                        elig = (
                            active
                            & (cur_rnd >= 30)
                            & (cur_rnd <= 42)
                            & ((st["cash"] >= 14000.0) | st["has_zomg"])
                            & ((st_i - last_cap_step[seat]) >= 25)
                        )
                        if elig.any():
                            for ei in np.flatnonzero(elig):
                                if map_harvest_cnt >= mirror_harvest_cap_per_map or len(harvested_mirror) >= 200:
                                    break
                                tm_c = tm_s[ei].copy()
                                tm_c[1:3] = False
                                tm_c[18:24] = False
                                harvested_mirror.append({
                                    "map_slug": slug,
                                    "seat": seat,
                                    "round": int(cur_rnd[ei]),
                                    "cash": float(st["cash"][ei]),
                                    "has_zomg": bool(st["has_zomg"][ei]),
                                    "obs": o_f[ei].copy(),
                                    "tm": tm_c,
                                    "pm": pm_s[ei].copy(),
                                    "h_act": h_s[:, ei : ei + 1, :].detach().cpu().clone(),
                                    "hc": hc_s[:, ei : ei + 1, :].detach().cpu().clone(),
                                    "map_summary": ms_g[0:1].detach().cpu().clone(),
                                })
                                last_cap_step[seat][ei] = st_i
                                map_harvest_cnt += 1

                o0_g = torch.from_numpy(o0_f).to(device=device, dtype=torch.float32)
                o1_g = torch.from_numpy(o1_f).to(device=device, dtype=torch.float32)
                o0_act = apply_sim2real_obs_mask(o0_g, s2r_mask)
                o1_act = apply_sim2real_obs_mask(o1_g, s2r_mask)
                tm0_g = torch.from_numpy(tm0).to(device=device)
                tm1_g = torch.from_numpy(tm1).to(device=device)
                tm0_g[:, 1:3] = False
                tm0_g[:, 18:24] = False
                tm1_g[:, 1:3] = False
                tm1_g[:, 18:24] = False
                pm0_g = torch.from_numpy(pm0.view(np.int32)).to(device=device)
                pm1_g = torch.from_numpy(pm1.view(np.int32)).to(device=device)
                pb0_g = torch.from_numpy(pb0.view(np.int64)).to(device=device)
                pb1_g = torch.from_numpy(pb1.view(np.int64)).to(device=device)
                mi_g = torch.from_numpy(mids).to(device=device)
                ms_step = ms_g.index_select(0, mi_g) if model.map_summary_dim > 0 else None

                out0 = act_v5_batch(
                    model=model, env=env, player_idx=0, env_indices_np=None,
                    obs_actor_gpu=o0_act, obs_priv_gpu=None, tmask_gpu=tm0_g, pmask_gpu=pm0_g,
                    place_bits_gpu=pb0_g, map_ids_gpu=mi_g, awake_mask_gpu=None, awake_mask_cpu=None,
                    h=h0, hc=None, bit_masks_64=bm64, bit_masks_24=bm24, bit_masks_16=None,
                    oracle_static_keys=ok_g, oracle_cand_xy=cxy_g, static_map_grid=None,
                    z_gpu=None, greedy=False, compute_logp=False, amp_dtype=torch.float32, map_summaries=ms_g,
                )
                out1 = act_v5_batch(
                    model=model, env=env, player_idx=1, env_indices_np=None,
                    obs_actor_gpu=o1_act, obs_priv_gpu=None, tmask_gpu=tm1_g, pmask_gpu=pm1_g,
                    place_bits_gpu=pb1_g, map_ids_gpu=mi_g, awake_mask_gpu=None, awake_mask_cpu=None,
                    h=h1, hc=None, bit_masks_64=bm64, bit_masks_24=bm24, bit_masks_16=None,
                    oracle_static_keys=ok_g, oracle_cand_xy=cxy_g, static_map_grid=None,
                    z_gpu=None, greedy=False, compute_logp=False, amp_dtype=torch.float32, map_summaries=ms_g,
                )
                h0 = out0["h"]
                h1 = out1["h"]
                _, hc0 = model.forward_critic_step(o0_g, hc0, z=None, map_summary=ms_step)
                _, hc1 = model.forward_critic_step(o1_g, hc1, z=None, map_summary=ms_step)

                # Track GZ & SMFC ability activations (action 16 = Ability on slot arg1)
                for seat, out_s, st in ((0, out0, st0), (1, out1, st1)):
                    ab_mask = active & (out_s["at_np"] == 16)
                    if ab_mask.any():
                        for ei in np.flatnonzero(ab_mask):
                            sl = int(out_s["arg1_np"][ei])
                            if 0 <= sl < NUM_TOWER_SLOTS:
                                if st["is_ace"][ei, sl] and st["p2"][ei, sl] >= 4:
                                    gza[seat][ei] += 1
                                elif st["is_dart"][ei, sl] and st["p2"][ei, sl] >= 4:
                                    smfca[seat][ei] += 1

                env.step_v5_into_bf16(
                    out0["at_np"], out0["arg1_np"], z_a2,
                    out1["at_np"], out1["arg1_np"], z_a2,
                    obs0, tm0, pm0, rew, done, rnd, win, aw0, dt0,
                    place_mode="oracle_ptr", cand_bits_p0=pb0,
                    obs_p1=obs1, type_mask_p1=tm1, ptr_mask_p1=pm1, cand_bits_p1=pb1,
                    awake_p1=aw1, dt_p1=dt1, map_ids=mids,
                )
                cur_rnd = rnd.copy()
                d_b = done > 0.5
                if d_b.any():
                    jd = d_b & (~finished)
                    for ei in np.flatnonzero(jd):
                        finished[ei] = True
                        end_rounds_m.append(int(rnd[ei]))
                        if win[ei] > 0:
                            p0_wins_m += 1
                        elif win[ei] < 0:
                            p1_wins_m += 1
                        else:
                            draws_m += 1
                    d_g = torch.from_numpy(d_b).to(device=device)
                    h0[:, d_g, :] = 0.0
                    hc0[:, d_g, :] = 0.0
                    h1[:, d_g, :] = 0.0
                    hc1[:, d_g, :] = 0.0
                    cur_rnd[d_b] = 1

            m_p30 = np.concatenate([p30[0], p30[1]]).tolist()
            m_p40 = np.concatenate([p40[0], p40[1]]).tolist()
            m_p42 = np.concatenate([p42[0], p42[1]]).tolist()
            m_gzb = np.concatenate([gzb[0], gzb[1]]).tolist()
            m_pgz = np.concatenate([pgz[0], pgz[1]]).tolist()
            m_gza = np.concatenate([gza[0], gza[1]]).tolist()
            m_psmfc = np.concatenate([psmfc[0], psmfc[1]]).tolist()
            m_smfca = np.concatenate([smfca[0], smfca[1]]).tolist()
            m_smfc = np.maximum(np.concatenate([psmfc[0], psmfc[1]]), np.concatenate([smfca[0], smfca[1]])).tolist()
            m_ace = np.concatenate([hace[0], hace[1]]).tolist()
            m_cash = np.concatenate([pcash[0], pcash[1]]).tolist()

            m_sum = _summarize_endurance_arrays(
                rounds=end_rounds_m, peak_30_plus=m_p30, peak_40_brf=m_p40, peak_42_brf=m_p42,
                gz_built=m_gzb, peak_gz=m_pgz, gz_abilities=m_gza,
                smfc_per_game=m_smfc, peak_smfc=m_psmfc, smfc_abilities=m_smfca,
                has_ace=m_ace, peak_cash=m_cash,
            )
            m_sum["mirror_p0_wdl"] = f"{p0_wins_m}-{draws_m}-{p1_wins_m}"
            m_sum["harvested_r30_42_states"] = int(map_harvest_cnt)
            block_a_per_map[slug] = m_sum

            pooled_a["rounds"].extend(end_rounds_m)
            pooled_a["peak_30_plus"].extend(m_p30)
            pooled_a["peak_40_brf"].extend(m_p40)
            pooled_a["peak_42_brf"].extend(m_p42)
            pooled_a["gz_built"].extend(m_gzb)
            pooled_a["peak_gz"].extend(m_pgz)
            pooled_a["gz_abilities"].extend(m_gza)
            pooled_a["smfc_per_game"].extend(m_smfc)
            pooled_a["peak_smfc"].extend(m_psmfc)
            pooled_a["smfc_abilities"].extend(m_smfca)
            pooled_a["has_ace"].extend(m_ace)
            pooled_a["peak_cash"].extend(m_cash)

            _log(
                f"[Block A][{slug}] 64g mirror: avgR={m_sum['avg_round']} maxR={m_sum['max_round']} "
                f"R30/35/40={m_sum['pct_r30_plus']:.1f}%/{m_sum['pct_r35_plus']:.1f}%/{m_sum['pct_r40_plus']:.1f}% | "
                f"3-0+={m_sum['peak_30_plus']:.2f} 4-0={m_sum['peak_40_brf']:.2f} 4-2={m_sum['peak_42_brf']:.2f} "
                f"GZ={m_sum['gz_built_per_game']:.3f} SMFC={m_sum['smfc_per_game']:.2f} Ace={m_sum['ace_pct']:.1f}% "
                f"peak$={m_sum['peak_cash_mean']:.0f} harvested={map_harvest_cnt}",
                log_file,
            )

    block_a_pooled = _summarize_endurance_arrays(**pooled_a)
    block_a_pooled["harvested_r30_42_states_total"] = len(harvested_mirror)
    block_a_res = {
        "max_ticks": 42000,
        "games_per_map": 64,
        "total_games": 192,
        "elapsed_s": round(time.perf_counter() - t_a0, 2),
        "per_map": block_a_per_map,
        "pooled": block_a_pooled,
    }

    # =========================================================================
    # BLOCK B1: 96g vs GrandmasterDfaBot (mode=21, 48g) & ProFarmBot (mode=5, 48g)
    #           from multimap_long4_brf_gz_ready_train.btdbarch (vortex + mondrian, max_ticks=42000)
    # =========================================================================
    t_b1_0 = time.perf_counter()
    snaps_all, _ = load_fork_archive(long4_arch)
    vortex_snaps = [s for s in snaps_all if str(getattr(s, "map_slug", "")) == "vortex"]
    mondrian_snaps = [s for s in snaps_all if str(getattr(s, "map_slug", "")) == "mondrian"]
    rng_b1 = np.random.default_rng(217201)
    pick_v = rng_b1.choice(len(vortex_snaps), size=24, replace=False)
    pick_m = rng_b1.choice(len(mondrian_snaps), size=24, replace=False)
    b1_snaps_by_map = {
        "vortex": ("data/maps/vortex.toml", [vortex_snaps[int(i)] for i in pick_v]),
        "mondrian": ("data/maps/mondrian.toml", [mondrian_snaps[int(i)] for i in pick_m]),
    }

    block_b1_res: Dict[str, Any] = {}
    with torch.no_grad():
        for b_idx, (bot_name, bot_mode) in enumerate((("GrandmasterDfaBot", 21), ("ProFarmBot", 5))):
            wins, draws, losses = 0, 0, 0
            per_map_b1: Dict[str, Any] = {}
            all_r, all_p30, all_p40, all_p42, all_n42 = [], [], [], [], []
            all_gzb, all_pgz, all_ngz, all_gza = [], [], [], []
            all_smfc, all_psmfc, all_smfca, all_ace, all_cash = [], [], [], [], []

            for m_i, (slug, (mp, sn_list)) in enumerate(b1_snaps_by_map.items()):
                B = len(sn_list)
                env = btdb_env.VecOffsideEnv(
                    data_dir, B, 6, 42000, bot_mode, 0.0, False, [mp], 0, True, False, 217210 + b_idx * 50 + m_i * 11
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
                aw = np.ones((B,), dtype=np.uint8)
                dt = np.ones((B,), dtype=np.uint8)
                z_a2 = np.zeros((B,), dtype=np.int64)

                for i, sn in enumerate(sn_list):
                    env.restore_env(i, sn)
                env.extract_obs_v5_into_bf16(
                    obs_u16, tm_np, pm_np, place_mode="oracle_ptr", cand_bits_p0=pb_np, map_ids=mids
                )
                obs0_f = (obs_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
                st_init = _extract_player_board_stats(obs0_f)

                p30_m = st_init["n_30_plus"].copy()
                p40_m = st_init["n_40_brf"].copy()
                p42_m = st_init["n_42_brf"].copy()
                init_42 = st_init["n_42_brf"].copy()
                pgz_m = st_init["n_gz"].copy()
                init_gz = st_init["n_gz"].copy()
                prev_gz_m = st_init["n_gz"].copy()
                gzb_m = np.zeros(B, dtype=np.int32)
                gza_m = np.zeros(B, dtype=np.int32)
                psmfc_m = st_init["n_smfc"].copy()
                smfca_m = np.zeros(B, dtype=np.int32)
                hace_m = st_init["has_ace"].copy()
                pcash_m = st_init["cash"].copy()

                h_l = model.init_hidden(B, device, dtype=torch.float32)
                finished = np.zeros((B,), dtype=np.bool_)
                w_m, d_m, l_m = 0, 0, 0
                r_m: List[int] = []

                for _ in range(42000 // 6 + 32):
                    if finished.all():
                        break
                    obs_f = (obs_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
                    st = _extract_player_board_stats(obs_f)
                    active = ~finished
                    p30_m = np.where(active, np.maximum(p30_m, st["n_30_plus"]), p30_m)
                    p40_m = np.where(active, np.maximum(p40_m, st["n_40_brf"]), p40_m)
                    p42_m = np.where(active, np.maximum(p42_m, st["n_42_brf"]), p42_m)
                    pgz_m = np.where(active, np.maximum(pgz_m, st["n_gz"]), pgz_m)
                    gzb_m = np.where(active, gzb_m + np.maximum(0, st["n_gz"] - prev_gz_m), gzb_m)
                    prev_gz_m = np.where(active, st["n_gz"], prev_gz_m)
                    psmfc_m = np.where(active, np.maximum(psmfc_m, st["n_smfc"]), psmfc_m)
                    hace_m = np.where(active, hace_m | st["has_ace"], hace_m)
                    pcash_m = np.where(active, np.maximum(pcash_m, st["cash"]), pcash_m)

                    obs_g = torch.from_numpy(obs_f).to(device=device, dtype=torch.float32)
                    obs_act = apply_sim2real_obs_mask(obs_g, s2r_mask)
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
                        z_gpu=None, greedy=False, compute_logp=False, amp_dtype=torch.float32, map_summaries=ms_g,
                    )
                    h_l = out_a["h"]

                    ab_mask = active & (out_a["at_np"] == 16)
                    if ab_mask.any():
                        for ei in np.flatnonzero(ab_mask):
                            sl = int(out_a["arg1_np"][ei])
                            if 0 <= sl < NUM_TOWER_SLOTS:
                                if st["is_ace"][ei, sl] and st["p2"][ei, sl] >= 4:
                                    gza_m[ei] += 1
                                elif st["is_dart"][ei, sl] and st["p2"][ei, sl] >= 4:
                                    smfca_m[ei] += 1

                    env.step_v5_into_bf16(
                        out_a["at_np"], out_a["arg1_np"], z_a2, None, None, None,
                        obs_u16, tm_np, pm_np, rew, done, rnd, win, aw, dt,
                        place_mode="oracle_ptr", cand_bits_p0=pb_np, map_ids=mids,
                    )
                    d_b = done > 0.5
                    if d_b.any():
                        jd = d_b & (~finished)
                        for ei in np.flatnonzero(jd):
                            finished[ei] = True
                            r_m.append(int(rnd[ei]))
                            if win[ei] > 0:
                                w_m += 1
                            elif win[ei] < 0:
                                l_m += 1
                            else:
                                d_m += 1
                        d_g = torch.from_numpy(d_b).to(device=device)
                        h_l[:, d_g, :] = 0.0

                n42_m = np.maximum(0, p42_m - init_42)
                ngz_m = np.maximum(0, pgz_m - init_gz)
                smfc_m = np.maximum(psmfc_m, smfca_m)
                wr_m, lo_m, hi_m = wilson_ci(w_m + 0.5 * d_m, w_m + d_m + l_m)
                msum = _summarize_endurance_arrays(
                    rounds=r_m, peak_30_plus=p30_m.tolist(), peak_40_brf=p40_m.tolist(),
                    peak_42_brf=p42_m.tolist(), gz_built=gzb_m.tolist(), peak_gz=pgz_m.tolist(),
                    gz_abilities=gza_m.tolist(), smfc_per_game=smfc_m.tolist(), peak_smfc=psmfc_m.tolist(),
                    smfc_abilities=smfca_m.tolist(), has_ace=hace_m.tolist(), peak_cash=pcash_m.tolist(),
                    net_new_42_brf=n42_m.tolist(), net_new_gz=ngz_m.tolist(),
                )
                msum.update({
                    "wdl": f"{w_m}-{d_m}-{l_m}",
                    "wr_pct": round(100.0 * wr_m, 2),
                    "wilson_ci95_pct": [round(100.0 * lo_m, 2), round(100.0 * hi_m, 2)],
                })
                per_map_b1[slug] = msum

                wins += w_m
                draws += d_m
                losses += l_m
                all_r.extend(r_m)
                all_p30.extend(p30_m.tolist())
                all_p40.extend(p40_m.tolist())
                all_p42.extend(p42_m.tolist())
                all_n42.extend(n42_m.tolist())
                all_gzb.extend(gzb_m.tolist())
                all_pgz.extend(pgz_m.tolist())
                all_ngz.extend(ngz_m.tolist())
                all_gza.extend(gza_m.tolist())
                all_smfc.extend(smfc_m.tolist())
                all_psmfc.extend(psmfc_m.tolist())
                all_smfca.extend(smfca_m.tolist())
                all_ace.extend(hace_m.tolist())
                all_cash.extend(pcash_m.tolist())

            tot = wins + draws + losses
            wr, lo, hi = wilson_ci(wins + 0.5 * draws, tot)
            bsum = _summarize_endurance_arrays(
                rounds=all_r, peak_30_plus=all_p30, peak_40_brf=all_p40, peak_42_brf=all_p42,
                gz_built=all_gzb, peak_gz=all_pgz, gz_abilities=all_gza,
                smfc_per_game=all_smfc, peak_smfc=all_psmfc, smfc_abilities=all_smfca,
                has_ace=all_ace, peak_cash=all_cash, net_new_42_brf=all_n42, net_new_gz=all_ngz,
            )
            bsum.update({
                "bot_mode": bot_mode,
                "wdl": f"{wins}-{draws}-{losses}",
                "wr_pct": round(100.0 * wr, 2),
                "wilson_ci95_pct": [round(100.0 * lo, 2), round(100.0 * hi, 2)],
                "per_map": per_map_b1,
            })
            block_b1_res[bot_name] = bsum
            _log(
                f"[Block B1][vs {bot_name} m={bot_mode}] 48g forks (vortex+mondrian): "
                f"WR={bsum['wr_pct']:.2f}% ({bsum['wdl']}, CI [{bsum['wilson_ci95_pct'][0]:.1f},{bsum['wilson_ci95_pct'][1]:.1f}]) "
                f"avgR={bsum['avg_round']} peak42={bsum['peak_42_brf']:.2f} (net+{bsum['net_new_42_brf_per_game']:.2f}) "
                f"gz_built={bsum['gz_built_per_game']:.3f} smfc={bsum['smfc_per_game']:.2f}",
                log_file,
            )
    block_b1_res["_meta"] = {"max_ticks": 42000, "total_games": 96, "elapsed_s": round(time.perf_counter() - t_b1_0, 2)}

    # =========================================================================
    # BLOCK B2: 96g Pure-R1 vs GrandmasterDfaBot (mode=21) on bloon_circles
    #           with pre-R24 all-out restriction: tm[:, 24:52] = False when round < 24
    # =========================================================================
    t_b2_0 = time.perf_counter()
    harvested_b2_r30_42: List[Dict[str, Any]] = []
    with torch.no_grad():
        B = 96
        env_b2 = btdb_env.VecOffsideEnv(
            data_dir, B, 6, 42000, 21, 0.0, False, [BLOON_CIRCLES_MAP_REL], 0, True, False, 217301
        )
        env_b2.set_disable_reserve(True)
        env_b2.set_wait1_only(True)
        cf_np, cxy_np = env_b2.v5_oracle_table(V5_ORACLE_K_DEFAULT)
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
        aw = np.ones((B,), dtype=np.uint8)
        dt = np.ones((B,), dtype=np.uint8)
        z_a2 = np.zeros((B,), dtype=np.int64)

        env_b2.reset_v5_into_bf16(
            obs_u16, tm_np, pm_np, place_mode="oracle_ptr", cand_bits_p0=pb_np, map_ids=mids
        )
        h_l = model.init_hidden(B, device, dtype=torch.float32)
        hc_l = model.init_critic_hidden(B, device, dtype=torch.float32)
        finished = np.zeros((B,), dtype=np.bool_)
        cur_rnd = np.ones((B,), dtype=np.int32)

        p30_b = np.zeros(B, dtype=np.int32)
        p40_b = np.zeros(B, dtype=np.int32)
        p42_b = np.zeros(B, dtype=np.int32)
        pgz_b = np.zeros(B, dtype=np.int32)
        prev_gz_b = np.zeros(B, dtype=np.int32)
        gzb_b = np.zeros(B, dtype=np.int32)
        gza_b = np.zeros(B, dtype=np.int32)
        psmfc_b = np.zeros(B, dtype=np.int32)
        smfca_b = np.zeros(B, dtype=np.int32)
        hace_b = np.zeros(B, dtype=np.bool_)
        pcash_b = np.zeros(B, dtype=np.float64)
        last_cap_b2 = np.full(B, -999, dtype=np.int32)

        wins_b2, draws_b2, losses_b2 = 0, 0, 0
        end_r_b2: List[int] = []
        win_r_b2: List[int] = []
        loss_r_b2: List[int] = []

        for st_i in range(42000 // 6 + 32):
            if finished.all():
                break
            obs_f = (obs_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
            st = _extract_player_board_stats(obs_f)
            active = ~finished
            p30_b = np.where(active, np.maximum(p30_b, st["n_30_plus"]), p30_b)
            p40_b = np.where(active, np.maximum(p40_b, st["n_40_brf"]), p40_b)
            p42_b = np.where(active, np.maximum(p42_b, st["n_42_brf"]), p42_b)
            pgz_b = np.where(active, np.maximum(pgz_b, st["n_gz"]), pgz_b)
            gzb_b = np.where(active, gzb_b + np.maximum(0, st["n_gz"] - prev_gz_b), gzb_b)
            prev_gz_b = np.where(active, st["n_gz"], prev_gz_b)
            psmfc_b = np.where(active, np.maximum(psmfc_b, st["n_smfc"]), psmfc_b)
            hace_b = np.where(active, hace_b | st["has_ace"], hace_b)
            pcash_b = np.where(active, np.maximum(pcash_b, st["cash"]), pcash_b)

            # Supplemental R30-R42 capture from B2 human-proxy games (up to 100 states)
            if len(harvested_b2_r30_42) < 100:
                elig = (
                    active
                    & (cur_rnd >= 30)
                    & (cur_rnd <= 42)
                    & ((st["cash"] >= 14000.0) | st["has_zomg"])
                    & ((st_i - last_cap_b2) >= 25)
                )
                if elig.any():
                    for ei in np.flatnonzero(elig):
                        if len(harvested_b2_r30_42) >= 100:
                            break
                        tm_c = tm_np[ei].copy()
                        tm_c[1:3] = False
                        tm_c[18:24] = False
                        harvested_b2_r30_42.append({
                            "map_slug": "bloon_circles",
                            "seat": 0,
                            "round": int(cur_rnd[ei]),
                            "cash": float(st["cash"][ei]),
                            "has_zomg": bool(st["has_zomg"][ei]),
                            "obs": obs_f[ei].copy(),
                            "tm": tm_c,
                            "pm": pm_np[ei].copy(),
                            "h_act": h_l[:, ei : ei + 1, :].detach().cpu().clone(),
                            "hc": hc_l[:, ei : ei + 1, :].detach().cpu().clone(),
                            "map_summary": ms_g[0:1].detach().cpu().clone(),
                        })
                        last_cap_b2[ei] = st_i

            obs_g = torch.from_numpy(obs_f).to(device=device, dtype=torch.float32)
            obs_act = apply_sim2real_obs_mask(obs_g, s2r_mask)
            tm_g = torch.from_numpy(tm_np).to(device=device)
            tm_g[:, 1:3] = False
            tm_g[:, 18:24] = False
            # Exact human-proxy endurance restriction: mask tm[:, 24:52] = False whenever round < 24
            pre_r24 = torch.from_numpy(cur_rnd < 24).to(device=device)
            if pre_r24.any():
                tm_g[pre_r24, 24:52] = False
            pm_g = torch.from_numpy(pm_np.view(np.int32)).to(device=device)
            pb_g = torch.from_numpy(pb_np.view(np.int64)).to(device=device)
            mi_g = torch.from_numpy(mids).to(device=device)
            ms_step = ms_g.index_select(0, mi_g) if model.map_summary_dim > 0 else None

            out_a = act_v5_batch(
                model=model, env=env_b2, player_idx=0, env_indices_np=None,
                obs_actor_gpu=obs_act, obs_priv_gpu=None, tmask_gpu=tm_g, pmask_gpu=pm_g,
                place_bits_gpu=pb_g, map_ids_gpu=mi_g, awake_mask_gpu=None, awake_mask_cpu=None,
                h=h_l, hc=None, bit_masks_64=bm64, bit_masks_24=bm24, bit_masks_16=None,
                oracle_static_keys=ok_g, oracle_cand_xy=cxy_g, static_map_grid=None,
                z_gpu=None, greedy=False, compute_logp=False, amp_dtype=torch.float32, map_summaries=ms_g,
            )
            h_l = out_a["h"]
            _, hc_l = model.forward_critic_step(obs_g, hc_l, z=None, map_summary=ms_step)

            ab_mask = active & (out_a["at_np"] == 16)
            if ab_mask.any():
                for ei in np.flatnonzero(ab_mask):
                    sl = int(out_a["arg1_np"][ei])
                    if 0 <= sl < NUM_TOWER_SLOTS:
                        if st["is_ace"][ei, sl] and st["p2"][ei, sl] >= 4:
                            gza_b[ei] += 1
                        elif st["is_dart"][ei, sl] and st["p2"][ei, sl] >= 4:
                            smfca_b[ei] += 1

            env_b2.step_v5_into_bf16(
                out_a["at_np"], out_a["arg1_np"], z_a2, None, None, None,
                obs_u16, tm_np, pm_np, rew, done, rnd, win, aw, dt,
                place_mode="oracle_ptr", cand_bits_p0=pb_np, map_ids=mids,
            )
            cur_rnd = rnd.copy()
            d_b = done > 0.5
            if d_b.any():
                jd = d_b & (~finished)
                for ei in np.flatnonzero(jd):
                    finished[ei] = True
                    r_val = int(rnd[ei])
                    end_r_b2.append(r_val)
                    if win[ei] > 0:
                        wins_b2 += 1
                        win_r_b2.append(r_val)
                    elif win[ei] < 0:
                        losses_b2 += 1
                        loss_r_b2.append(r_val)
                    else:
                        draws_b2 += 1
                d_g = torch.from_numpy(d_b).to(device=device)
                h_l[:, d_g, :] = 0.0
                hc_l[:, d_g, :] = 0.0
                cur_rnd[d_b] = 1

    smfc_b2 = np.maximum(psmfc_b, smfca_b)
    wr_b2, lo_b2, hi_b2 = wilson_ci(wins_b2 + 0.5 * draws_b2, wins_b2 + draws_b2 + losses_b2)
    r_b2_arr = np.asarray(end_r_b2, dtype=np.int32)
    block_b2_res = _summarize_endurance_arrays(
        rounds=end_r_b2, peak_30_plus=p30_b.tolist(), peak_40_brf=p40_b.tolist(),
        peak_42_brf=p42_b.tolist(), gz_built=gzb_b.tolist(), peak_gz=pgz_b.tolist(),
        gz_abilities=gza_b.tolist(), smfc_per_game=smfc_b2.tolist(), peak_smfc=psmfc_b.tolist(),
        smfc_abilities=smfca_b.tolist(), has_ace=hace_b.tolist(), peak_cash=pcash_b.tolist(),
    )
    block_b2_res.update({
        "map": "bloon_circles",
        "bot": "GrandmasterDfaBot",
        "bot_mode": 21,
        "max_ticks": 42000,
        "mask_rule": "tm[:, 24:52] = False whenever round < 24",
        "wdl": f"{wins_b2}-{draws_b2}-{losses_b2}",
        "wr_pct": round(100.0 * wr_b2, 2),
        "wilson_ci95_pct": [round(100.0 * lo_b2, 2), round(100.0 * hi_b2, 2)],
        "avg_round_wins": round(float(np.mean(win_r_b2)), 2) if win_r_b2 else 0.0,
        "avg_round_losses": round(float(np.mean(loss_r_b2)), 2) if loss_r_b2 else 0.0,
        "survival_round_buckets": {
            "lt_R24": int((r_b2_arr < 24).sum()),
            "R24_29": int(((r_b2_arr >= 24) & (r_b2_arr <= 29)).sum()),
            "R30_34": int(((r_b2_arr >= 30) & (r_b2_arr <= 34)).sum()),
            "R35_39": int(((r_b2_arr >= 35) & (r_b2_arr <= 39)).sum()),
            "R40_plus": int((r_b2_arr >= 40).sum()),
        },
        "harvested_r30_42_states": len(harvested_b2_r30_42),
        "elapsed_s": round(time.perf_counter() - t_b2_0, 2),
    })
    _log(
        f"[Block B2][bloon_circles pre-R24 masked vs GM] 96g: WR={block_b2_res['wr_pct']:.2f}% ({block_b2_res['wdl']}) "
        f"avgR={block_b2_res['avg_round']} maxR={block_b2_res['max_round']} "
        f"R30/35/40={block_b2_res['pct_r30_plus']:.1f}%/{block_b2_res['pct_r35_plus']:.1f}%/{block_b2_res['pct_r40_plus']:.1f}% | "
        f"4-2={block_b2_res['peak_42_brf']:.2f} GZ={block_b2_res['gz_built_per_game']:.3f} SMFC={block_b2_res['smfc_per_game']:.2f} "
        f"buckets={block_b2_res['survival_round_buckets']}",
        log_file,
    )

    # =========================================================================
    # BLOCK C: Policy Probs, Raw tower_ptr_logits(verb=P2), and Critic dV_net
    # =========================================================================
    t_c0 = time.perf_counter()

    def _stats_1d(vals: np.ndarray) -> Dict[str, Any]:
        arr = np.asarray(vals, dtype=np.float64).reshape(-1)
        if arr.size == 0:
            return {"n_slots": 0, "mean": None, "median": None, "std": None, "min": None, "max": None}
        return {
            "n_slots": int(arr.size),
            "mean": round(float(arr.mean()), 4),
            "median": round(float(np.median(arr)), 4),
            "std": round(float(arr.std()), 4),
            "min": round(float(arr.min()), 4),
            "max": round(float(arr.max()), 4),
        }

    @torch.no_grad()
    def _analyze_state_batch(
        label: str,
        obs_np: np.ndarray,
        tm_np_in: np.ndarray,
        pm_np_in: np.ndarray,
        ms_t: torch.Tensor,
        h_in: Optional[torch.Tensor],
        hc_in: Optional[torch.Tensor],
    ) -> Dict[str, Any]:
        N = int(obs_np.shape[0])
        if N == 0:
            return {"label": label, "n_states": 0}

        tm_use = tm_np_in.copy()
        tm_use[:, 1:3] = False
        tm_use[:, 18:24] = False

        obs_g = torch.from_numpy(obs_np).to(device=device, dtype=torch.float32)
        obs_act = apply_sim2real_obs_mask(obs_g, s2r_mask)
        tm_g = torch.from_numpy(tm_use).to(device=device)
        pm_g = torch.from_numpy(pm_np_in.view(np.int32)).to(device=device)
        pm_p12_bool = (pm_g[:, :2].unsqueeze(-1) & bm24.view(1, 1, 24)) != 0
        ms_u = ms_t.to(device=device, dtype=torch.float32) if model.map_summary_dim > 0 else None

        h0 = h_in.to(device=device, dtype=torch.float32) if h_in is not None else model.init_hidden(N, device, dtype=torch.float32)
        hc0 = hc_in.to(device=device, dtype=torch.float32) if hc_in is not None else model.init_critic_hidden(N, device, dtype=torch.float32)

        if bool(getattr(model, "legal_target_cond", False)):
            tl, ho, _ = model.forward_actor_step(obs_act, h0, z=None, map_summary=ms_u, ptr_mask=pm_p12_bool)
        else:
            tl, ho, _ = model.forward_actor_step(obs_act, h0, z=None, map_summary=ms_u)
        tl_m = tl.masked_fill(~tm_g, -1e9)
        p_type = torch.softmax(tl_m, dim=-1).cpu().numpy()

        rv_base, _ = model.forward_critic_step(obs_g, hc0, z=None, map_summary=ms_u)
        v_base = model.value_from_raw(rv_base).cpu().numpy()

        # Raw tower_ptr_logits for verb=P1 (0) and verb=P2 (1) across all N states
        v_p1 = torch.zeros((N,), device=device, dtype=torch.long)
        v_p2 = torch.ones((N,), device=device, dtype=torch.long)
        pl_p1 = model.tower_ptr_logits(ho, obs_act, v_p1).cpu().numpy()  # (N, 24)
        pl_p2 = model.tower_ptr_logits(ho, obs_act, v_p2).cpu().numpy()  # (N, 24)

        tw = obs_np[:, OWN_TOWERS_START:OWN_TOWERS_END].reshape(N, NUM_TOWER_SLOTS, TOWER_FEAT_DIM)
        pres = tw[:, :, 0] > 0.5
        is_dart = pres & (tw[:, :, 1] > 0.5)
        is_farm = pres & (tw[:, :, 2] > 0.5)
        is_ace = pres & (tw[:, :, 3] > 0.5)
        p1 = np.rint(tw[:, :, 6] * 4.0).astype(np.int32)
        p2 = np.rint(tw[:, :, 7] * 4.0).astype(np.int32)

        bits24 = (np.uint32(1) << np.arange(24, dtype=np.uint32))[None, :]
        pm_p1_b = (pm_np_in[:, 0:1] & bits24) != 0
        pm_p2_b = (pm_np_in[:, 1:2] & bits24) != 0

        brf30_slot = is_farm & (p1 == 3) & pm_p1_b & tm_use[:, 6:7]
        brf4x_slot = is_farm & (p1 == 4) & (p2 < 2) & pm_p2_b & tm_use[:, 7:8]
        gz03_slot = is_ace & (p2 == 3) & pm_p2_b & tm_use[:, 7:8]

        idx_brf30 = np.flatnonzero(brf30_slot.any(axis=1))
        idx_brf4x = np.flatnonzero(brf4x_slot.any(axis=1))
        idx_gz03 = np.flatnonzero(gz03_slot.any(axis=1))

        def _probe_prob(idxs: np.ndarray, act_idx: int, pl_mat: np.ndarray, tgt_mask: np.ndarray, legal_mask: np.ndarray) -> Dict[str, Any]:
            if idxs.size == 0:
                return {"n_legal": 0, "p_type_pct": None, "p_ptr_given_type_pct": None, "joint_p_pct": None, "p_wait1_pct": None}
            lm = legal_mask[idxs]
            pl_sub = np.where(lm, pl_mat[idxs], -1e9)
            pl_shift = pl_sub - pl_sub.max(axis=1, keepdims=True)
            ex = np.exp(pl_shift) * lm.astype(np.float64)
            p_ptr = ex / np.maximum(ex.sum(axis=1, keepdims=True), 1e-12)
            p_tgt = (p_ptr * tgt_mask[idxs].astype(np.float64)).sum(axis=1)
            pt = p_type[idxs, act_idx]
            pw = p_type[idxs, 0]
            return {
                "n_legal": int(idxs.size),
                "p_type_pct": round(100.0 * float(pt.mean()), 4),
                "p_ptr_given_type_pct": round(100.0 * float(p_tgt.mean()), 4),
                "joint_p_pct": round(100.0 * float((pt * p_tgt).mean()), 4),
                "p_wait1_pct": round(100.0 * float(pw.mean()), 4),
            }

        # Raw tower_ptr_logits(verb=P2) by tower class across ALL states & on GZ-legal states
        cls_masks_present = {
            "ace_03": is_ace & (p2 == 3),
            "dart": is_dart,
            "farm_sub": is_farm & (p1 < 4),
            "farm_brf": is_farm & (p1 >= 4),
        }
        cls_masks_legal_p2 = {k: (m & pm_p2_b) for k, m in cls_masks_present.items()}

        raw_ptr_p2_all_present = {k: _stats_1d(pl_p2[m]) for k, m in cls_masks_present.items()}
        raw_ptr_p2_all_legal = {k: _stats_1d(pl_p2[m]) for k, m in cls_masks_legal_p2.items()}

        # Head-to-head raw logits specifically on states where ace_03 IS legal for UpgradeP2
        gz_h2h: Dict[str, Any] = {"n_states": int(idx_gz03.size)}
        if idx_gz03.size > 0:
            gz_h2h["legal_p2_logits"] = {
                k: _stats_1d(pl_p2[idx_gz03][cls_masks_legal_p2[k][idx_gz03]])
                for k in ("ace_03", "dart", "farm_sub", "farm_brf")
            }
            gz_h2h["present_logits"] = {
                k: _stats_1d(pl_p2[idx_gz03][cls_masks_present[k][idx_gz03]])
                for k in ("ace_03", "dart", "farm_sub", "farm_brf")
            }
            margins: List[float] = []
            argmax_ace = 0
            top_competitor_counts: Dict[str, int] = {"dart": 0, "farm_sub": 0, "farm_brf": 0, "other_ace": 0, "only_ace": 0}
            for si in idx_gz03:
                ace_slots = np.flatnonzero(gz03_slot[si])
                other_slots = np.flatnonzero(pm_p2_b[si] & (~gz03_slot[si]))
                best_ace = float(pl_p2[si, ace_slots].max())
                if other_slots.size == 0:
                    argmax_ace += 1
                    top_competitor_counts["only_ace"] += 1
                    continue
                best_other_idx = int(other_slots[int(np.argmax(pl_p2[si, other_slots]))])
                best_other = float(pl_p2[si, best_other_idx])
                margins.append(best_ace - best_other)
                if best_ace > best_other:
                    argmax_ace += 1
                if is_dart[si, best_other_idx]:
                    top_competitor_counts["dart"] += 1
                elif is_farm[si, best_other_idx] and p1[si, best_other_idx] >= 4:
                    top_competitor_counts["farm_brf"] += 1
                elif is_farm[si, best_other_idx]:
                    top_competitor_counts["farm_sub"] += 1
                else:
                    top_competitor_counts["other_ace"] += 1
            gz_h2h["ace_minus_best_other_legal"] = _stats_1d(np.asarray(margins, dtype=np.float64))
            gz_h2h["pct_ace03_is_argmax"] = round(100.0 * argmax_ace / float(idx_gz03.size), 2)
            gz_h2h["top_competitor_class_counts"] = top_competitor_counts

        # Critic counterfactual dV_net & dV_gross for 3-0->4-0 BRF and 0-3->0-4 GZ
        # Also include synthetic-slot counterfactual if natural legal states are sparse on mirror states
        critic_dv: Dict[str, Any] = {}
        for cname, idxs, smask, kind, post_p1, post_p2, cost in (
            ("brf_30_to_40", idx_brf30[:150], brf30_slot, "farm", 4, None, 12500.0),
            ("gz_03_to_04", idx_gz03[:150], gz03_slot, "ace", None, 4, 14000.0),
        ):
            n_c = int(idxs.size)
            if n_c == 0:
                critic_dv[cname] = {"n": 0, "dV_net": None, "dV_gross": None}
                continue
            o_pre = obs_np[idxs].copy()
            o_net = obs_np[idxs].copy()
            o_grs = obs_np[idxs].copy()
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
            hc_sub = hc0[:, idxs, :].contiguous()
            ms_sub = ms_u[idxs] if ms_u is not None else None
            vp = model.value_from_raw(model.forward_critic_step(pre_g, hc_sub, z=None, map_summary=ms_sub)[0]).cpu().numpy()
            vn = model.value_from_raw(model.forward_critic_step(net_g, hc_sub, z=None, map_summary=ms_sub)[0]).cpu().numpy()
            vg = model.value_from_raw(model.forward_critic_step(grs_g, hc_sub, z=None, map_summary=ms_sub)[0]).cpu().numpy()
            critic_dv[cname] = {
                "n": n_c,
                "dV_net": _bootstrap_mean_ci(vn - vp, n_boot=3000, seed=217401),
                "dV_gross": _bootstrap_mean_ci(vg - vp, n_boot=3000, seed=217402),
            }

        return {
            "label": label,
            "n_states": N,
            "critic_v_mean": round(float(v_base.mean()), 5),
            "critic_v_std": round(float(v_base.std()), 5),
            "policy_probs": {
                "brf_30_to_40": _probe_prob(idx_brf30, 6, pl_p1, brf30_slot, pm_p1_b),
                "brf_4x_to_42": _probe_prob(idx_brf4x, 7, pl_p2, brf4x_slot, pm_p2_b),
                "gz_03_to_04": _probe_prob(idx_gz03, 7, pl_p2, gz03_slot, pm_p2_b),
            },
            "raw_tower_ptr_logits_verb_p2": {
                "all_states_present_slots": raw_ptr_p2_all_present,
                "all_states_legal_p2_slots": raw_ptr_p2_all_legal,
                "gz03_legal_states_h2h": gz_h2h,
            },
            "critic_dv": critic_dv,
        }

    # C1: Harvested R30-R42 mirror states from Block A
    if harvested_mirror:
        hm_obs = np.stack([x["obs"] for x in harvested_mirror], axis=0)
        hm_tm = np.stack([x["tm"] for x in harvested_mirror], axis=0)
        hm_pm = np.stack([x["pm"] for x in harvested_mirror], axis=0)
        hm_h = torch.cat([x["h_act"] for x in harvested_mirror], dim=1)
        hm_hc = torch.cat([x["hc"] for x in harvested_mirror], dim=1)
        hm_ms = torch.cat([x["map_summary"] for x in harvested_mirror], dim=0)
        c_mirror = _analyze_state_batch("block_a_r30_42_mirror_states", hm_obs, hm_tm, hm_pm, hm_ms, hm_h, hm_hc)
        c_mirror["meta"] = {
            "round_min": int(min(x["round"] for x in harvested_mirror)),
            "round_max": int(max(x["round"] for x in harvested_mirror)),
            "mean_cash": round(float(np.mean([x["cash"] for x in harvested_mirror])), 1),
            "n_cash_ge_14k": int(sum(1 for x in harvested_mirror if x["cash"] >= 14000.0)),
            "n_has_zomg": int(sum(1 for x in harvested_mirror if x["has_zomg"])),
            "per_map_counts": {
                sl: int(sum(1 for x in harvested_mirror if x["map_slug"] == sl))
                for sl in ("bloon_circles", "vortex", "mondrian")
            },
        }
    else:
        c_mirror = {"label": "block_a_r30_42_mirror_states", "n_states": 0}

    # C1b: Supplemental harvested R30-R42 states from Block B2 (if any)
    if harvested_b2_r30_42:
        hb_obs = np.stack([x["obs"] for x in harvested_b2_r30_42], axis=0)
        hb_tm = np.stack([x["tm"] for x in harvested_b2_r30_42], axis=0)
        hb_pm = np.stack([x["pm"] for x in harvested_b2_r30_42], axis=0)
        hb_h = torch.cat([x["h_act"] for x in harvested_b2_r30_42], dim=1)
        hb_hc = torch.cat([x["hc"] for x in harvested_b2_r30_42], dim=1)
        hb_ms = torch.cat([x["map_summary"] for x in harvested_b2_r30_42], dim=0)
        c_b2 = _analyze_state_batch("block_b2_r30_42_bloon_circles_states", hb_obs, hb_tm, hb_pm, hb_ms, hb_h, hb_hc)
    else:
        c_b2 = {"label": "block_b2_r30_42_bloon_circles_states", "n_states": 0}

    # C2: Mondrian 500 cash-ready archive snaps
    env_m = btdb_env.VecOffsideEnv(
        data_dir, 1, 6, 42000, 26, 0.0, False, ["data/maps/mondrian.toml"], 0, True, False, 217410
    )
    env_m.set_disable_reserve(True)
    env_m.set_wait1_only(True)
    cf_m, _ = env_m.v5_oracle_table(V5_ORACLE_K_DEFAULT)
    ms_m1 = build_cand_map_summary(torch.from_numpy(cf_m).to(device=device, dtype=torch.float32)).to(device=device, dtype=torch.float32)

    m_obs_l, m_tm_l, m_pm_l = [], [], []
    o1_m = np.empty((1, V5_OBS_DIM), np.uint16)
    tm1_m = np.empty((1, V5_NUM_TYPES), np.bool_)
    pm1_m = np.empty((1, V5_NUM_PTR_TYPES), np.uint32)
    pb1_m = np.empty((1, 3, 2), np.uint64)
    mi1_m = np.zeros((1,), np.int64)
    for sn in mondrian_snaps:
        env_m.restore_env(0, sn)
        env_m.extract_obs_v5_into_bf16(o1_m, tm1_m, pm1_m, place_mode="oracle_ptr", cand_bits_p0=pb1_m, map_ids=mi1_m)
        m_obs_l.append(((o1_m[0].astype(np.uint32) << np.uint32(16)).view(np.float32)).copy())
        m_tm_l.append(tm1_m[0].copy())
        m_pm_l.append(pm1_m[0].copy())
    m_obs = np.stack(m_obs_l, axis=0)
    m_tm = np.stack(m_tm_l, axis=0)
    m_pm = np.stack(m_pm_l, axis=0)
    c_mondrian = _analyze_state_batch(
        "mondrian_cash_ready_500_snaps", m_obs, m_tm, m_pm, ms_m1.expand(len(mondrian_snaps), -1), None, None
    )

    block_c_res = {
        "elapsed_s": round(time.perf_counter() - t_c0, 2),
        "mirror_r30_42_states": c_mirror,
        "b2_r30_42_states": c_b2,
        "mondrian_cash_ready_snaps": c_mondrian,
    }
    _log(
        f"[Block C] Mirror R30-42 n={c_mirror['n_states']} | B2 R30-42 n={c_b2['n_states']} | "
        f"Mondrian n={c_mondrian['n_states']} | "
        f"Mondrian P(30->40)={c_mondrian['policy_probs']['brf_30_to_40']['joint_p_pct']}% "
        f"P(4x->42)={c_mondrian['policy_probs']['brf_4x_to_42']['joint_p_pct']}% "
        f"P(03->04 GZ)={c_mondrian['policy_probs']['gz_03_to_04']['joint_p_pct']}% | "
        f"Mondrian GZ raw P2 logits={c_mondrian['raw_tower_ptr_logits_verb_p2']['gz03_legal_states_h2h'].get('legal_p2_logits')}",
        log_file,
    )

    payload = {
        "schema": "v5_phase2_v4_endurance_probe_v1",
        "timestamp_utc": _utc_now(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "device": str(device),
        "v4_ckpt": v4_ckpt,
        "block_a_mirror_192g": block_a_res,
        "block_b1_long4_forks_96g": block_b1_res,
        "block_b2_bloon_circles_pre_r24_masked_96g": block_b2_res,
        "block_c_policy_ptr_critic_probe": block_c_res,
    }
    _write_json_atomic(out_json, payload)
    return 0


# =============================================================================
# PART 2 H2H & FORK-H2H WORKER (Dedicated GPU Subprocess with Explicit max_ticks)
# =============================================================================

def _eval_fork_h2h_mirrored_impl(
    *,
    model_a: Any,
    model_b: Any,
    snaps_by_slug: Mapping[str, Tuple[str, List[Any]]],
    data_dir: str,
    max_ticks: int,
    device: Any,
    s2r_mask: Any,
    seed: int,
) -> Dict[str, Any]:
    import btdb_env
    import torch
    from rl.cand_map_summary import build_cand_map_summary
    from rl.train_v5 import (
        NUM_TOWER_SLOTS,
        V5_NUM_PTR_TYPES,
        V5_NUM_TYPES,
        V5_OBS_DIM,
        V5_ORACLE_K_DEFAULT,
        _make_bit_masks_24,
        _make_bit_masks_64,
        act_v5_batch,
        apply_sim2real_obs_mask,
    )
    from scripts.eval_v5_scoreboard import two_proportion_z, wilson_ci

    bm64 = _make_bit_masks_64(device)
    bm24 = _make_bit_masks_24(device)

    def _run_half(m_p0: Any, m_p1: Any, half_seed: int) -> Dict[str, Any]:
        p0_wins, draws, p1_wins = 0, 0, 0
        p0_scores: List[float] = []
        end_rounds: List[int] = []
        telem = [
            {"p40": [], "p42": [], "n42": [], "gzb": [], "pgz": [], "smfc": [], "ace": [], "cash": []}
            for _ in range(2)
        ]

        with torch.no_grad():
            for m_i, (slug, (mp, sn_list)) in enumerate(snaps_by_slug.items()):
                B = len(sn_list)
                env = btdb_env.VecOffsideEnv(
                    data_dir, B, 6, max_ticks, 0, 0.0, False, [mp], 0, True, False, half_seed + m_i * 31
                )
                env.set_disable_reserve(True)
                env.set_wait1_only(True)
                cf_np, cxy_np = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
                cf_g = torch.from_numpy(cf_np).to(device=device, dtype=torch.float32)
                cxy_g = torch.from_numpy(cxy_np).to(device=device, dtype=torch.float32)
                ms_g = build_cand_map_summary(cf_g).to(device=device, dtype=torch.float32)
                ok0 = m_p0.encode_oracle_static_keys(cf_g)
                ok1 = m_p1.encode_oracle_static_keys(cf_g)

                obs0 = np.empty((B, V5_OBS_DIM), dtype=np.uint16)
                tm0 = np.empty((B, V5_NUM_TYPES), dtype=np.bool_)
                pm0 = np.empty((B, V5_NUM_PTR_TYPES), dtype=np.uint32)
                pb0 = np.empty((B, 3, 2), dtype=np.uint64)
                obs1 = np.empty((B, V5_OBS_DIM), dtype=np.uint16)
                tm1 = np.empty((B, V5_NUM_TYPES), dtype=np.bool_)
                pm1 = np.empty((B, V5_NUM_PTR_TYPES), dtype=np.uint32)
                pb1 = np.empty((B, 3, 2), dtype=np.uint64)
                mids = np.zeros((B,), dtype=np.int64)
                rew = np.empty((B,), dtype=np.float32)
                done = np.empty((B,), dtype=np.float32)
                rnd = np.empty((B,), dtype=np.int32)
                win = np.empty((B,), dtype=np.int32)
                aw0 = np.ones((B,), dtype=np.uint8)
                dt0 = np.ones((B,), dtype=np.uint8)
                aw1 = np.ones((B,), dtype=np.uint8)
                dt1 = np.ones((B,), dtype=np.uint8)
                z_a2 = np.zeros((B,), dtype=np.int64)

                for i, sn in enumerate(sn_list):
                    env.restore_env(i, sn)
                env.extract_obs_v5_into_bf16(
                    obs0, tm0, pm0, place_mode="oracle_ptr", cand_bits_p0=pb0,
                    obs_p1=obs1, type_mask_p1=tm1, ptr_mask_p1=pm1, cand_bits_p1=pb1, map_ids=mids,
                )
                st0_init = _extract_player_board_stats((obs0.astype(np.uint32) << np.uint32(16)).view(np.float32))
                st1_init = _extract_player_board_stats((obs1.astype(np.uint32) << np.uint32(16)).view(np.float32))

                init_42 = [st0_init["n_42_brf"].copy(), st1_init["n_42_brf"].copy()]
                p40 = [st0_init["n_40_brf"].copy(), st1_init["n_40_brf"].copy()]
                p42 = [st0_init["n_42_brf"].copy(), st1_init["n_42_brf"].copy()]
                pgz = [st0_init["n_gz"].copy(), st1_init["n_gz"].copy()]
                prev_gz = [st0_init["n_gz"].copy(), st1_init["n_gz"].copy()]
                gzb = [np.zeros(B, dtype=np.int32), np.zeros(B, dtype=np.int32)]
                psmfc = [st0_init["n_smfc"].copy(), st1_init["n_smfc"].copy()]
                smfca = [np.zeros(B, dtype=np.int32), np.zeros(B, dtype=np.int32)]
                hace = [st0_init["has_ace"].copy(), st1_init["has_ace"].copy()]
                pcash = [st0_init["cash"].copy(), st1_init["cash"].copy()]

                h0 = m_p0.init_hidden(B, device, dtype=torch.float32)
                h1 = m_p1.init_hidden(B, device, dtype=torch.float32)
                finished = np.zeros((B,), dtype=np.bool_)
                slot_scores = np.full(B, 0.5, dtype=np.float64)
                slot_rnds = np.zeros(B, dtype=np.int32)

                for _ in range(max_ticks // 6 + 32):
                    if finished.all():
                        break
                    o0_f = (obs0.astype(np.uint32) << np.uint32(16)).view(np.float32)
                    o1_f = (obs1.astype(np.uint32) << np.uint32(16)).view(np.float32)
                    st0 = _extract_player_board_stats(o0_f)
                    st1 = _extract_player_board_stats(o1_f)
                    active = ~finished

                    for seat, st in ((0, st0), (1, st1)):
                        p40[seat] = np.where(active, np.maximum(p40[seat], st["n_40_brf"]), p40[seat])
                        p42[seat] = np.where(active, np.maximum(p42[seat], st["n_42_brf"]), p42[seat])
                        pgz[seat] = np.where(active, np.maximum(pgz[seat], st["n_gz"]), pgz[seat])
                        gzb[seat] = np.where(active, gzb[seat] + np.maximum(0, st["n_gz"] - prev_gz[seat]), gzb[seat])
                        prev_gz[seat] = np.where(active, st["n_gz"], prev_gz[seat])
                        psmfc[seat] = np.where(active, np.maximum(psmfc[seat], st["n_smfc"]), psmfc[seat])
                        hace[seat] = np.where(active, hace[seat] | st["has_ace"], hace[seat])
                        pcash[seat] = np.where(active, np.maximum(pcash[seat], st["cash"]), pcash[seat])

                    o0_g = apply_sim2real_obs_mask(torch.from_numpy(o0_f).to(device=device, dtype=torch.float32), s2r_mask)
                    o1_g = apply_sim2real_obs_mask(torch.from_numpy(o1_f).to(device=device, dtype=torch.float32), s2r_mask)
                    tm0_g = torch.from_numpy(tm0).to(device=device)
                    tm1_g = torch.from_numpy(tm1).to(device=device)
                    tm0_g[:, 1:3] = False
                    tm0_g[:, 18:24] = False
                    tm1_g[:, 1:3] = False
                    tm1_g[:, 18:24] = False
                    pm0_g = torch.from_numpy(pm0.view(np.int32)).to(device=device)
                    pm1_g = torch.from_numpy(pm1.view(np.int32)).to(device=device)
                    pb0_g = torch.from_numpy(pb0.view(np.int64)).to(device=device)
                    pb1_g = torch.from_numpy(pb1.view(np.int64)).to(device=device)
                    mi_g = torch.from_numpy(mids).to(device=device)

                    out0 = act_v5_batch(
                        model=m_p0, env=env, player_idx=0, env_indices_np=None,
                        obs_actor_gpu=o0_g, obs_priv_gpu=None, tmask_gpu=tm0_g, pmask_gpu=pm0_g,
                        place_bits_gpu=pb0_g, map_ids_gpu=mi_g, awake_mask_gpu=None, awake_mask_cpu=None,
                        h=h0, hc=None, bit_masks_64=bm64, bit_masks_24=bm24, bit_masks_16=None,
                        oracle_static_keys=ok0, oracle_cand_xy=cxy_g, static_map_grid=None,
                        z_gpu=None, greedy=False, compute_logp=False, amp_dtype=torch.float32, map_summaries=ms_g,
                    )
                    out1 = act_v5_batch(
                        model=m_p1, env=env, player_idx=1, env_indices_np=None,
                        obs_actor_gpu=o1_g, obs_priv_gpu=None, tmask_gpu=tm1_g, pmask_gpu=pm1_g,
                        place_bits_gpu=pb1_g, map_ids_gpu=mi_g, awake_mask_gpu=None, awake_mask_cpu=None,
                        h=h1, hc=None, bit_masks_64=bm64, bit_masks_24=bm24, bit_masks_16=None,
                        oracle_static_keys=ok1, oracle_cand_xy=cxy_g, static_map_grid=None,
                        z_gpu=None, greedy=False, compute_logp=False, amp_dtype=torch.float32, map_summaries=ms_g,
                    )
                    h0, h1 = out0["h"], out1["h"]

                    for seat, out_s, st in ((0, out0, st0), (1, out1, st1)):
                        ab_m = active & (out_s["at_np"] == 16)
                        if ab_m.any():
                            for ei in np.flatnonzero(ab_m):
                                sl = int(out_s["arg1_np"][ei])
                                if 0 <= sl < NUM_TOWER_SLOTS and st["is_dart"][ei, sl] and st["p2"][ei, sl] >= 4:
                                    smfca[seat][ei] += 1

                    env.step_v5_into_bf16(
                        out0["at_np"], out0["arg1_np"], z_a2,
                        out1["at_np"], out1["arg1_np"], z_a2,
                        obs0, tm0, pm0, rew, done, rnd, win, aw0, dt0,
                        place_mode="oracle_ptr", cand_bits_p0=pb0,
                        obs_p1=obs1, type_mask_p1=tm1, ptr_mask_p1=pm1, cand_bits_p1=pb1,
                        awake_p1=aw1, dt_p1=dt1, map_ids=mids,
                    )
                    d_b = done > 0.5
                    if d_b.any():
                        jd = d_b & (~finished)
                        for ei in np.flatnonzero(jd):
                            finished[ei] = True
                            slot_rnds[ei] = int(rnd[ei])
                            if win[ei] > 0:
                                p0_wins += 1
                                slot_scores[ei] = 1.0
                            elif win[ei] < 0:
                                p1_wins += 1
                                slot_scores[ei] = 0.0
                            else:
                                draws += 1
                                slot_scores[ei] = 0.5
                        d_g = torch.from_numpy(d_b).to(device=device)
                        h0[:, d_g, :] = 0.0
                        h1[:, d_g, :] = 0.0

                p0_scores.extend(slot_scores.tolist())
                end_rounds.extend(slot_rnds.tolist())
                for seat in (0, 1):
                    telem[seat]["p40"].extend(p40[seat].tolist())
                    telem[seat]["p42"].extend(p42[seat].tolist())
                    telem[seat]["n42"].extend(np.maximum(0, p42[seat] - init_42[seat]).tolist())
                    telem[seat]["gzb"].extend(gzb[seat].tolist())
                    telem[seat]["pgz"].extend(pgz[seat].tolist())
                    telem[seat]["smfc"].extend(np.maximum(psmfc[seat], smfca[seat]).tolist())
                    telem[seat]["ace"].extend(hace[seat].tolist())
                    telem[seat]["cash"].extend(pcash[seat].tolist())

        return {
            "p0_wins": p0_wins, "draws": draws, "p1_wins": p1_wins,
            "completed": p0_wins + draws + p1_wins,
            "p0_scores": p0_scores, "rounds": end_rounds,
            "telem_p0": telem[0], "telem_p1": telem[1],
        }

    ab = _run_half(model_a, model_b, seed)
    ba = _run_half(model_b, model_a, seed)

    a_wins = ab["p0_wins"] + ba["p1_wins"]
    b_wins = ab["p1_wins"] + ba["p0_wins"]
    draws = ab["draws"] + ba["draws"]
    tot = a_wins + draws + b_wins
    wr, lo, hi = wilson_ci(a_wins + 0.5 * draws, tot)

    a_p0_eff = ab["p0_wins"] + 0.5 * ab["draws"]
    a_p1_eff = ba["p1_wins"] + 0.5 * ba["draws"]
    wr_p0, _, _ = wilson_ci(a_p0_eff, ab["completed"])
    wr_p1, _, _ = wilson_ci(a_p1_eff, ba["completed"])
    skew_pp = round(100.0 * (wr_p0 - wr_p1), 2)
    skew_z = round(two_proportion_z(a_p0_eff, ab["completed"], a_p1_eff, ba["completed"]), 3)

    pair_scores = [0.5 * (sa + (1.0 - sb)) for sa, sb in zip(ab["p0_scores"], ba["p0_scores"])]
    plo, phi = _paired_bootstrap_ci(pair_scores, seed=seed ^ 0x5A17)

    all_r = np.asarray(ab["rounds"] + ba["rounds"], dtype=np.float64)

    def _merge_telem(t0: Dict[str, List[Any]], t1: Dict[str, List[Any]]) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for k in ("p40", "p42", "n42", "gzb", "pgz", "smfc", "ace", "cash"):
            arr = np.asarray(t0[k] + t1[k], dtype=np.float64)
            if k == "ace":
                out["ace_pct"] = round(100.0 * float(arr.mean()), 2)
            elif k == "cash":
                out["peak_cash_mean"] = round(float(arr.mean()), 1)
            else:
                out[k] = round(float(arr.mean()), 4)
        return out

    return {
        "games": int(tot),
        "wdl": f"{a_wins}-{draws}-{b_wins}",
        "wr_pct": round(100.0 * wr, 2),
        "wilson_ci95_pct": [round(100.0 * lo, 2), round(100.0 * hi, 2)],
        "paired_ci95_pct": [round(100.0 * plo, 2), round(100.0 * phi, 2)],
        "a_as_p0_wr_pct": round(100.0 * wr_p0, 2),
        "a_as_p1_wr_pct": round(100.0 * wr_p1, 2),
        "seat_skew_pp": skew_pp,
        "seat_skew_z": skew_z,
        "avg_round": round(float(all_r.mean()), 2) if all_r.size else 0.0,
        "max_round": int(all_r.max()) if all_r.size else 0,
        "pct_r30_plus": round(100.0 * float((all_r >= 30).mean()), 2) if all_r.size else 0.0,
        "pct_r35_plus": round(100.0 * float((all_r >= 35).mean()), 2) if all_r.size else 0.0,
        "pct_r40_plus": round(100.0 * float((all_r >= 40).mean()), 2) if all_r.size else 0.0,
        "attacker_telem": _merge_telem(ab["telem_p0"], ba["telem_p1"]),
        "v4_telem": _merge_telem(ab["telem_p1"], ba["telem_p0"]),
    }


def run_h2h_worker(job_json_path: Path) -> int:
    import btdb_env
    import torch
    from rl.train_v5 import V5_OBS_DIM, build_sim2real_obs_mask, load_v5_model
    from scripts.build_fork_archive import load_fork_archive
    from scripts.eval_v5_scoreboard import _load_v5_for_eval, evaluate_v5_h2h_pair

    spec = json.loads(job_json_path.read_text(encoding="utf-8"))
    data_dir = str(spec.get("data_dir", "data"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    s2r_amp = build_sim2real_obs_mask(int(V5_OBS_DIM), device, amp_dtype)
    s2r_f32 = build_sim2real_obs_mask(int(V5_OBS_DIM), device, torch.float32)
    offside_hash = str(btdb_env.sim_hash(data_dir, [OFFSIDE_MAP_REL]))

    cache: Dict[str, Tuple[Any, Dict[str, Any]]] = {}

    def _get(p_str: str) -> Tuple[Any, Dict[str, Any]]:
        k = str(Path(p_str).resolve())
        if k not in cache:
            cache[k] = _load_v5_for_eval(
                Path(p_str), device, amp_dtype, expected_sim_hash=offside_hash, allow_hash_mismatch=True
            )
        return cache[k]

    results: Dict[str, Any] = {}
    for pair in spec.get("pairs", []):
        m_a, meta_a = _get(pair["ckpt_a"])
        m_b, meta_b = _get(pair["ckpt_b"])
        kw = dict(
            model_a=m_a, model_b=m_b, data_dir=data_dir, map_paths=list(pair["map_paths"]),
            n_games=int(pair["n_games"]), batch_size=int(pair.get("batch_size", 100)),
            frame_skip=6, max_ticks=int(pair.get("max_ticks", 28000)),
            greedy=False, sim2real_mask=s2r_amp, device=device, amp_dtype=amp_dtype,
            forbid_farm_a=bool(meta_a.get("forbid_farm", False)),
            forbid_farm_b=bool(meta_b.get("forbid_farm", False)),
            forbid_subbrf_farm_p2_a=bool(meta_a.get("forbid_subbrf_farm_p2", False)),
            forbid_subbrf_farm_p2_b=bool(meta_b.get("forbid_subbrf_farm_p2", False)),
            disable_reserve_a=bool(meta_a.get("disable_reserve", True)),
            disable_reserve_b=bool(meta_b.get("disable_reserve", True)),
            wait1_only_a=bool(meta_a.get("wait1_only", True)),
            wait1_only_b=bool(meta_b.get("wait1_only", True)),
            seed=int(pair.get("seed", 217500)),
        )
        try:
            res = evaluate_v5_h2h_pair(**kw, use_cuda_graph=(device.type == "cuda"))
        except RuntimeError:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            res = evaluate_v5_h2h_pair(**kw, use_cuda_graph=False)
        results[str(pair["label"])] = {
            "games": int(res["completed"]),
            "wdl": f"{res['a_wins']}-{res['draws']}-{res['b_wins']}",
            "wr_pct": round(float(res["wr_pct"]), 2),
            "wilson_ci95_pct": [round(float(res["ci_lo_pct"]), 2), round(float(res["ci_hi_pct"]), 2)],
            "paired_ci95_pct": [round(float(res["paired_ci_lo_pct"]), 2), round(float(res["paired_ci_hi_pct"]), 2)],
            "a_as_p0_wr_pct": float(res.get("a_as_p0_wr_pct", 0.0)),
            "a_as_p1_wr_pct": float(res.get("a_as_p1_wr_pct", 0.0)),
            "seat_skew_pp": float(res.get("seat_skew_pp", 0.0)),
            "seat_skew_z": float(res.get("seat_skew_z", 0.0)),
            "avg_round": float(res.get("avg_round", 0.0)),
            "r18_pct": float(res.get("r18_pct", 0.0)),
            "r20_pct": float(res.get("r20_pct", 0.0)),
            "r25_pct": float(res.get("r25_pct", 0.0)),
            "max_ticks": int(pair.get("max_ticks", 28000)),
        }

    fork_h2h_results: Dict[str, Any] = {}
    for fjob in spec.get("fork_h2h_pairs", []):
        m_a_f32, _ = load_v5_model(fjob["ckpt_a"], device, allow_hash_mismatch=True)
        m_b_f32, _ = load_v5_model(fjob["ckpt_b"], device, allow_hash_mismatch=True)
        m_a_f32 = m_a_f32.to(device=device, dtype=torch.float32).eval()
        m_b_f32 = m_b_f32.to(device=device, dtype=torch.float32).eval()
        snaps_all, _ = load_fork_archive(str(fjob["archive"]))
        rng = np.random.default_rng(int(fjob.get("seed", 217800)))
        snaps_per_map = int(fjob.get("snaps_per_map", 20))  # 20 x 4 maps x 2 seats = 160g
        snaps_by_slug: Dict[str, Tuple[str, List[Any]]] = {}
        for slug, mp in zip(LONG4_SLUGS, LONG4_MAPS):
            pool_s = [s for s in snaps_all if str(getattr(s, "map_slug", "")) == slug]
            pick = rng.choice(len(pool_s), size=min(snaps_per_map, len(pool_s)), replace=False)
            snaps_by_slug[slug] = (mp, [pool_s[int(i)] for i in pick])
        fork_h2h_results[str(fjob["label"])] = _eval_fork_h2h_mirrored_impl(
            model_a=m_a_f32,
            model_b=m_b_f32,
            snaps_by_slug=snaps_by_slug,
            data_dir=data_dir,
            max_ticks=int(fjob.get("max_ticks", 42000)),
            device=device,
            s2r_mask=s2r_f32,
            seed=int(fjob.get("seed", 217800)),
        )

    _write_json_atomic(
        Path(spec["out_json"]),
        {"timestamp_utc": _utc_now(), "results": results, "fork_h2h_results": fork_h2h_results},
    )
    return 0


# =============================================================================
# PART 2 ORCHESTRATOR: 3 Hard mode=0 (512/512 Pure vs v4) 400u Red-Team Exploiters
# =============================================================================

def build_redteam_cmd(
    *,
    name: str,
    map_paths: Sequence[str],
    max_ticks: int,
    init_ckpt: Path,
    target_dir: Path,
    save_dir: Path,
    log_file: Path,
    seed: int,
    dpq_ltc: bool,
    fork_stages_json: Optional[Path] = None,
    data_dir: str = "data",
) -> List[str]:
    cmd = [
        PY_EXE, "-m", "rl.train_v5",
        "--data-dir", data_dir,
        "--map-paths", *list(map_paths),
        "--save-dir", str(save_dir),
        "--run-name", f"v4_redteam_{name}",
        "--init-ckpt", str(init_ckpt),
        "--mode", "0",
        "--league-dir", str(target_dir),
        "--league-frac", "1.0",
        "--pfsp-mode", "uniform",
        "--pfsp-k-sim", "1",
        "--num-envs", "512",
        "--rollout-steps", "256",
        "--ppo-epochs", "2",
        "--minibatches", "8",
        "--lr", "2.0e-4",
        "--lr-end", "4.0e-5",
        "--critic-lr", "5.0e-4",
        "--ent-coef", "0.004",
        "--ent-coef-end", "0.0005",
        "--sub-ent-mult", "0.10",
        "--actor-adam-eps", "1e-7",
        "--clip-coef", "0.15",
        "--target-kl", "0.02",
        "--gamma", "1.0",
        "--gae-lambda", "0.996",
        "--kl-anchor-coef", "0.0",
        "--shaping", "0.0",
        "--max-ticks", str(int(max_ticks)),
        "--map-summary-dim", "48",
        "--tower-encoder-mode", "decoupled_v1",
        "--sim2real",
        "--wait1-only",
        "--disable-reserve",
        "--no-dual-selfplay",
        "--v4-league-frac", "0",
        "--allow-hash-mismatch",
        "--critic-warmup-updates", "0",
        "--no-zero-critic-farm-p2-init",
        "--search-every", "0",
        "--updates", "400",
        "--save-every", "100",
        "--exploiter-early-stop-wr", "0.0",
        "--seed", str(int(seed)),
        "--log-file", str(log_file),
    ]
    if dpq_ltc:
        cmd.extend(["--decoupled-ptr-query", "--legal-target-cond"])
    if fork_stages_json is not None:
        cmd.extend([
            "--fork-stages-json", str(fork_stages_json),
            "--fork-match-map",
            "--fork-burnin", "4",
        ])
    return cmd


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Phase-A Hard Red-Team & R35-R45 Endurance Probe for main_s16_search_v4.")
    ap.add_argument("--log-root", type=str, default="logs/phase2_search_v4_redteam")
    ap.add_argument("--ckpt-root", type=str, default="checkpoints_phase2_v4_redteam")
    ap.add_argument("--data-dir", type=str, default="data")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--skip-prune", action="store_true")
    ap.add_argument("--part1-worker-json", type=str, default="")
    ap.add_argument("--h2h-worker-json", type=str, default="")
    args = ap.parse_args(argv)

    if args.part1_worker_json:
        return run_part1_worker(Path(args.part1_worker_json))
    if args.h2h_worker_json:
        return run_h2h_worker(Path(args.h2h_worker_json))

    log_root = REPO_ROOT / args.log_root
    ckpt_root = REPO_ROOT / args.ckpt_root
    log_root.mkdir(parents=True, exist_ok=True)
    ckpt_root.mkdir(parents=True, exist_ok=True)
    campaign_log = log_root / "campaign.log"

    v4_ckpt = REPO_ROOT / V4_CKPT_REL
    rush_init = REPO_ROOT / RUSH_INIT_REL
    v3_init = REPO_ROOT / V3_INIT_REL
    long4_arch = REPO_ROOT / LONG4_ARCHIVE_REL
    five_map_arch = REPO_ROOT / FIVE_MAP_ARCHIVE_REL
    for req in (v4_ckpt, rush_init, v3_init, long4_arch, five_map_arch):
        if not req.is_file():
            raise FileNotFoundError(f"Missing required input: {req}")

    # Create target_v4 directory (strictly ONLY main_s16_search_v4.pt)
    target_v4_dir = ckpt_root / "target_v4"
    target_v4_dir.mkdir(parents=True, exist_ok=True)
    for old in target_v4_dir.glob("*.pt"):
        if old.name != "main_s16_search_v4.pt":
            old.unlink()
    _link_or_copy(v4_ckpt, target_v4_dir / "main_s16_search_v4.pt")

    # Write fork stages JSON for Red-Team #3 (0.20 -> 0.0 over u0..250, 0.0 over u250..400)
    fork_stages_path = log_root / "fork_stages_long4_endurance.json"
    fork_stages_payload = {
        "schema": "v5_fork_stages_v1",
        "description": "Red-Team #3 Long-4 endurance fork curriculum: anneal multimap_5map_brf_gz_ready_train.btdbarch 0.20 -> 0.0 over u0..250, then 0.0 pure R1 over u250..400.",
        "stages": [
            {
                "name": "long4_brf_gz_anneal_20_to_0",
                "start_upd": 0,
                "end_upd": 250,
                "schedule": "linear",
                "prob_start": 0.20,
                "prob_end": 0.0,
                "archives": [{"path": FIVE_MAP_ARCHIVE_REL, "weight": 1.0}],
            },
            {
                "name": "long4_pure_r1_tail",
                "start_upd": 250,
                "end_upd": 400,
                "schedule": "linear",
                "prob_start": 0.0,
                "prob_end": 0.0,
                "archives": [{"path": FIVE_MAP_ARCHIVE_REL, "weight": 1.0}],
            },
        ],
    }
    _write_json_atomic(fork_stages_path, fork_stages_payload)

    redteam_specs: List[Dict[str, Any]] = [
        {
            "name": "off100_s3_rush",
            "map_paths": [OFFSIDE_MAP_REL],
            "max_ticks": 28000,
            "init_ckpt": rush_init,
            "dpq_ltc": False,
            "fork_stages_json": None,
            "seed": 217001,
            "eval_tag": "offside_200g",
            "eval_maps": [OFFSIDE_MAP_REL],
            "eval_max_ticks": 28000,
            "eval_fork_160g": False,
        },
        {
            "name": "off100_s1_main",
            "map_paths": [OFFSIDE_MAP_REL],
            "max_ticks": 28000,
            "init_ckpt": v4_ckpt,
            "dpq_ltc": True,
            "fork_stages_json": None,
            "seed": 217002,
            "eval_tag": "offside_200g",
            "eval_maps": [OFFSIDE_MAP_REL],
            "eval_max_ticks": 28000,
            "eval_fork_160g": False,
        },
        {
            "name": "long4_endurance",
            "map_paths": list(LONG4_MAPS),
            "max_ticks": 42000,
            "init_ckpt": v3_init,
            "dpq_ltc": True,
            "fork_stages_json": fork_stages_path,
            "seed": 217003,
            "eval_tag": "long4_200g",
            "eval_maps": list(LONG4_MAPS),
            "eval_max_ticks": 42000,
            "eval_fork_160g": True,
        },
    ]

    if args.dry_run:
        cmds = {}
        for sp in redteam_specs:
            cmds[sp["name"]] = build_redteam_cmd(
                name=sp["name"],
                map_paths=sp["map_paths"],
                max_ticks=sp["max_ticks"],
                init_ckpt=sp["init_ckpt"],
                target_dir=target_v4_dir,
                save_dir=ckpt_root / sp["name"],
                log_file=log_root / f"train_{sp['name']}.log",
                seed=sp["seed"],
                dpq_ltc=sp["dpq_ltc"],
                fork_stages_json=sp["fork_stages_json"],
                data_dir=args.data_dir,
            )
        print(json.dumps({
            "dry_run": "PASS",
            "target_v4_files": [p.name for p in target_v4_dir.glob("*.pt")],
            "fork_stages_json": str(fork_stages_path),
            "redteam_cmds": cmds,
        }, indent=2))
        return 0

    t_all = time.perf_counter()

    # =========================================================================
    # PART 1: R35-R45 BRF/GZ Endurance Mirror & Human-Proxy Stress Probe
    # =========================================================================
    part1_out = log_root / "part1_endurance_probe.json"
    if not part1_out.is_file():
        _log("=== PART 1: R35-R45 BRF/GZ Endurance Probe (Blocks A, B1, B2, C) ===", campaign_log)
        part1_job = log_root / "part1_job.json"
        _write_json_atomic(part1_job, {
            "data_dir": args.data_dir,
            "v4_ckpt": str(v4_ckpt),
            "long4_archive": str(long4_arch),
            "out_json": str(part1_out),
            "log_file": str(campaign_log),
        })
        dt_p1 = _run_cmd(
            [PY_EXE, str(Path(__file__).resolve()), "--part1-worker-json", str(part1_job)],
            log_path=log_root / "part1_worker.log",
            label="part1:endurance_probe",
        )
        _log(f"Part 1 complete in {dt_p1:.1f}s -> {part1_out}", campaign_log)
    part1_data = json.loads(part1_out.read_text(encoding="utf-8"))

    # =========================================================================
    # PART 2: 3 Dedicated Hard mode=0 (512/512 Pure vs v4) 400u Red-Team Exploiters
    # =========================================================================
    redteam_results: Dict[str, Any] = {}
    for sp_i, sp in enumerate(redteam_specs):
        nm = sp["name"]
        rt_dir = ckpt_root / nm
        rt_log = log_root / f"train_{nm}.log"
        rt_eval_json = log_root / f"eval_{nm}.json"
        best_pt = rt_dir / "best.pt"

        train_wall_s = 0.0
        if not best_pt.is_file() and not (rt_dir / "latest.pt").is_file():
            _log(f"=== PART 2.{sp_i + 1}: Training Red-Team Exploiter `{nm}` (mode=0, 400u, max_ticks={sp['max_ticks']}) ===", campaign_log)
            cmd = build_redteam_cmd(
                name=nm,
                map_paths=sp["map_paths"],
                max_ticks=sp["max_ticks"],
                init_ckpt=sp["init_ckpt"],
                target_dir=target_v4_dir,
                save_dir=rt_dir,
                log_file=rt_log,
                seed=sp["seed"],
                dpq_ltc=sp["dpq_ltc"],
                fork_stages_json=sp["fork_stages_json"],
                data_dir=args.data_dir,
            )
            train_wall_s = _run_cmd(cmd, label=f"redteam_train:{nm}")
            _log(f"[{nm}] Training finished in {train_wall_s:.1f}s", campaign_log)

        if not rt_eval_json.is_file():
            _log(f"[{nm}] Evaluating all 4 iterates {{u100,u200,u300,u400}} on 200g mirrored H2H (max_ticks={sp['eval_max_ticks']})...", campaign_log)
            pairs = []
            iter_paths: Dict[str, Path] = {}
            for u in ITERATES:
                p_u = rt_dir / f"ckpt_u{u}.pt"
                if not p_u.is_file() and u == 400 and (rt_dir / "latest.pt").is_file():
                    p_u = rt_dir / "latest.pt"
                if not p_u.is_file():
                    raise FileNotFoundError(f"Missing iterate checkpoint for {nm}: {p_u}")
                iter_paths[f"u{u}"] = p_u
                pairs.append({
                    "label": f"{nm}:u{u}",
                    "ckpt_a": str(p_u),
                    "ckpt_b": str(v4_ckpt),
                    "map_paths": list(sp["eval_maps"]),
                    "n_games": 200,
                    "batch_size": 100,
                    "max_ticks": int(sp["eval_max_ticks"]),
                    "seed": 217600 + sp_i * 100 + (u // 100),
                })

            job_p = log_root / f"h2h_job_{nm}.json"
            out_p = log_root / f"h2h_out_{nm}.json"
            _write_json_atomic(job_p, {"data_dir": args.data_dir, "out_json": str(out_p), "pairs": pairs, "fork_h2h_pairs": []})
            _run_cmd(
                [PY_EXE, str(Path(__file__).resolve()), "--h2h-worker-json", str(job_p)],
                log_path=log_root / f"h2h_{nm}.log",
                label=f"h2h:{nm}:iterates",
            )
            h2h_raw = json.loads(out_p.read_text(encoding="utf-8"))["results"]
            iter_map = {f"u{u}": h2h_raw[f"{nm}:u{u}"] for u in ITERATES}
            best_it = max(iter_map, key=lambda k: float(iter_map[k]["wr_pct"]))
            best_src = iter_paths[best_it]
            shutil.copy2(best_src, best_pt)
            _log(
                f"[{nm}] Iterates WR%: "
                + " | ".join(f"{k}={iter_map[k]['wr_pct']:.2f}% ({iter_map[k]['wdl']})" for k in iter_map)
                + f" -> BEST={best_it} ({iter_map[best_it]['wr_pct']:.2f}%) saved to {best_pt}",
                campaign_log,
            )

            fork_160_res: Optional[Dict[str, Any]] = None
            if sp["eval_fork_160g"]:
                _log(f"[{nm}] Evaluating BEST iterate ({best_it}) on 160g mirrored Long-4 cash-ready forks (max_ticks=42000)...", campaign_log)
                fjob_p = log_root / f"h2h_fork_job_{nm}.json"
                fout_p = log_root / f"h2h_fork_out_{nm}.json"
                _write_json_atomic(fjob_p, {
                    "data_dir": args.data_dir,
                    "out_json": str(fout_p),
                    "pairs": [],
                    "fork_h2h_pairs": [{
                        "label": f"{nm}_{best_it}_long4_forks_160g",
                        "ckpt_a": str(best_pt),
                        "ckpt_b": str(v4_ckpt),
                        "archive": str(long4_arch),
                        "snaps_per_map": 20,  # 20 x 4 maps x 2 seats = 160g mirrored
                        "max_ticks": 42000,
                        "seed": 217850,
                    }],
                })
                _run_cmd(
                    [PY_EXE, str(Path(__file__).resolve()), "--h2h-worker-json", str(fjob_p)],
                    log_path=log_root / f"h2h_fork_{nm}.log",
                    label=f"h2h_fork:{nm}:160g",
                )
                fork_160_res = json.loads(fout_p.read_text(encoding="utf-8"))["fork_h2h_results"][f"{nm}_{best_it}_long4_forks_160g"]
                _log(
                    f"[{nm}] 160g Long-4 Cash-Ready Fork H2H ({best_it} vs v4): "
                    f"WR={fork_160_res['wr_pct']:.2f}% ({fork_160_res['wdl']}, paired CI {fork_160_res['paired_ci95_pct']}, "
                    f"skew={fork_160_res['seat_skew_pp']}pp) avgR={fork_160_res['avg_round']} "
                    f"R30/35/40={fork_160_res['pct_r30_plus']}%/{fork_160_res['pct_r35_plus']}%/{fork_160_res['pct_r40_plus']}% | "
                    f"atk_telem={fork_160_res['attacker_telem']} | v4_telem={fork_160_res['v4_telem']}",
                    campaign_log,
                )

            rt_rec: Dict[str, Any] = {
                "name": nm,
                "mode": 0,
                "map_paths": list(sp["map_paths"]),
                "max_ticks": int(sp["max_ticks"]),
                "init_ckpt": str(sp["init_ckpt"]),
                "dpq_ltc": bool(sp["dpq_ltc"]),
                "seed": int(sp["seed"]),
                "train_wall_s": train_wall_s,
                "train_curve": _parse_train_curve(rt_log),
                "iterates": iter_map,
                "best_iterate": best_it,
                "best_ckpt": str(best_pt),
                "best_wr_pct": float(iter_map[best_it]["wr_pct"]),
                "best_wdl": str(iter_map[best_it]["wdl"]),
                "best_paired_ci95_pct": iter_map[best_it]["paired_ci95_pct"],
                "best_wilson_ci95_pct": iter_map[best_it]["wilson_ci95_pct"],
                "best_seat_skew_pp": float(iter_map[best_it]["seat_skew_pp"]),
                "best_avg_round": float(iter_map[best_it]["avg_round"]),
                "promote_to_v5_sparring_gt55": bool(
                    float(iter_map[best_it]["wr_pct"]) > 55.0
                    or (fork_160_res is not None and float(fork_160_res["wr_pct"]) > 55.0)
                ),
            }
            if fork_160_res is not None:
                rt_rec["long4_forks_160g"] = fork_160_res
            _write_json_atomic(rt_eval_json, rt_rec)

        redteam_results[nm] = json.loads(rt_eval_json.read_text(encoding="utf-8"))

    # =========================================================================
    # DISK HYGIENE: Keep ONLY best.pt per red-team exploiter, prune intermediates & target_v4
    # =========================================================================
    pruned_files, pruned_bytes = 0, 0
    if not args.skip_prune:
        if target_v4_dir.is_dir():
            for f in target_v4_dir.rglob("*"):
                if f.is_file():
                    pruned_files += 1
                    pruned_bytes += f.stat().st_size
            shutil.rmtree(target_v4_dir, ignore_errors=True)
        for sp in redteam_specs:
            rt_dir = ckpt_root / sp["name"]
            if rt_dir.is_dir() and (rt_dir / "best.pt").is_file():
                for pat in ("ckpt_u*.pt", "latest.pt"):
                    for f in rt_dir.glob(pat):
                        pruned_files += 1
                        pruned_bytes += f.stat().st_size
                        f.unlink()
    free_gb = round(shutil.disk_usage(str(REPO_ROOT)).free / (1024 ** 3), 2)

    breakers_gt55 = [nm for nm, r in redteam_results.items() if r.get("promote_to_v5_sparring_gt55")]
    worst_rt_name = max(redteam_results, key=lambda k: float(redteam_results[k]["best_wr_pct"]))
    worst_rt_wr = float(redteam_results[worst_rt_name]["best_wr_pct"])

    summary = {
        "schema": "v5_phase2_v4_redteam_and_endurance_summary_v1",
        "timestamp_utc": _utc_now(),
        "total_wall_s": round(time.perf_counter() - t_all, 2),
        "target_ckpt": V4_CKPT_REL,
        "part1_endurance_probe": part1_data,
        "part2_hard_mode0_redteam": {
            "exploiters": redteam_results,
            "worst_r1_redteam_name": worst_rt_name,
            "worst_r1_redteam_wr_pct": worst_rt_wr,
            "breakers_gt_55_for_v5_sparring": breakers_gt55,
        },
        "disk_hygiene": {
            "pruned_files": pruned_files,
            "pruned_gb": round(pruned_bytes / (1024 ** 3), 3),
            "c_drive_free_gb": free_gb,
        },
    }
    summary_path = log_root / "summary.json"
    _write_json_atomic(summary_path, summary)
    _log(
        f"=== PHASE-A V4 RED-TEAM & ENDURANCE PROBE COMPLETE === "
        f"worst_R1_redteam={worst_rt_name} ({worst_rt_wr:.2f}%) | "
        f"breakers(>55%)={breakers_gt55} | pruned={pruned_files} files ({summary['disk_hygiene']['pruned_gb']:.2f} GB) | "
        f"C: free={free_gb:.2f} GB -> {summary_path}",
        campaign_log,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
